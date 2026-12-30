"""Unit tests for synthetic utterance generation and real-speech tagging (LLD 01)."""

from __future__ import annotations

import io
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Self

from src.common.tags import UNIVERSAL_TAG_NAMES, strip_tags
from src.data.generate_synthetic import (
    DEFAULT_DOMAINS,
    OpenAICompatibleLLMGenerator,
    TemplateGenerator,
    UtteranceGenerator,
    generate_dataset,
)
from src.data.tag_real_speech import (
    OpenAICompatibleLLMTagger,
    RuleBasedAnchorTagger,
    tag_real_speech_jsonl,
)
from src.data.validate_tags import validate_roundtrip, validate_tagged_text


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))

    def read(self) -> bytes:
        return self._buf.read()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        return False


class _FlakyGenerator(UtteranceGenerator):
    """Returns invalid outputs on odd calls to test rejection/retry stats."""

    def __init__(self) -> None:
        self.calls = 0

    def generate_one(self, domain: str, rng: random.Random) -> str:
        self.calls += 1
        if self.calls % 2 == 1:
            return f"Bad [UNKNOWN] {self.calls} [/UNKNOWN] utterance."
        return f"Call [PER] User {self.calls} [/PER] at [TIME] 5 pm [/TIME]."


class TestGenerateSynthetic(unittest.TestCase):
    def test_determinism_and_schema(self) -> None:
        gen = TemplateGenerator()
        recs_a, sum_a = generate_dataset(gen, count=60, seed=42, valid_ratio=0.1)
        recs_b, sum_b = generate_dataset(gen, count=60, seed=42, valid_ratio=0.1)
        self.assertEqual(recs_a, recs_b)
        self.assertEqual(sum_a, sum_b)
        self.assertEqual(len(recs_a), 60)
        self.assertEqual(sum_a["rejected"], 0)
        self.assertEqual(sum_a["splits"], {"train": 54, "valid": 6})

        for i, rec in enumerate(recs_a, start=1):
            self.assertEqual(rec["id"], f"synth_{i:06d}")
            self.assertIn(rec["domain"], DEFAULT_DOMAINS)
            self.assertIn(rec["split"], ("train", "valid"))
            self.assertEqual(strip_tags(str(rec["text"])), rec["clean_text"])
            res = validate_tagged_text(str(rec["text"]), check_whitespace=True)
            self.assertTrue(res.valid, f"Invalid record {rec['id']}: {res.errors}")
            self.assertEqual(rec["spans"], [[t, s] for t, s in res.spans])

    def test_diversity_domains_and_all_12_tags(self) -> None:
        gen = TemplateGenerator()
        records, summary = generate_dataset(gen, count=500, seed=7, valid_ratio=0.05)
        self.assertEqual(len(records), 500)
        self.assertEqual(summary["rejected"], 0)

        unique_texts = {rec["text"] for rec in records}
        self.assertEqual(len(unique_texts), 500)

        # At least 5 domains covered (we have 6 default domains).
        domains = summary["domains"]
        self.assertIsInstance(domains, dict)
        self.assertGreaterEqual(len(domains), 5)
        for dom in DEFAULT_DOMAINS:
            self.assertIn(dom, domains)

        # All 12 universal tags covered.
        tag_counts = summary["tag_counts"]
        self.assertIsInstance(tag_counts, dict)
        for tag in UNIVERSAL_TAG_NAMES:
            self.assertGreater(tag_counts.get(tag, 0), 0, f"Missing tag {tag}")

        # Spoken ASR email format (no '@' or '.' that become <unk> in base tokens.json)
        # and no mid-sentence capitalized verb after lead-in phrases.
        lead_ins = (
            "Hey, ",
            "Please ",
            "Can you ",
            "Kindly ",
            "Could you ",
            "Remember to ",
            "Hi, please ",
            "I need to ",
            "Just a note to ",
        )
        for rec in records:
            for tag_name, span_text in rec["spans"]:  # type: ignore[union-attr]
                if tag_name == "EMAIL":
                    self.assertNotIn("@", span_text)
                    self.assertNotIn(".", span_text)
                    self.assertIn(" at ", span_text)
                    self.assertIn(" dot ", span_text)
            clean = str(rec["clean_text"])
            for lead in lead_ins:
                if clean.startswith(lead):
                    rest = clean[len(lead):]
                    first_word = rest.split(" ", 1)[0]
                    self.assertFalse(
                        first_word in {"Call", "Send", "Forward", "Email", "Set", "Tell", "Refund", "Check", "Meet", "Pay", "Follow", "Reach", "Do", "Did", "Can", "Please", "I", "We", "My"},
                        f"Unexpected capitalized word after lead-in: {clean!r}",
                    )

    def test_large_scale_uniqueness_smoke(self) -> None:
        gen = TemplateGenerator()
        records, summary = generate_dataset(gen, count=2000, seed=123, valid_ratio=0.05)
        self.assertEqual(len(records), 2000)
        self.assertEqual(summary["rejected"], 0)
        self.assertEqual(len({r["text"] for r in records}), 2000)

    def test_rejects_and_retries_invalid_generated_utterances(self) -> None:
        gen = _FlakyGenerator()
        records, summary = generate_dataset(gen, count=5, seed=1, valid_ratio=0.2)
        self.assertEqual(len(records), 5)
        self.assertEqual(summary["rejected"], 5)
        self.assertEqual(summary["attempts"], 10)
        self.assertIn("Unknown or invalid tag '[UNKNOWN]'", summary["rejection_reasons"])

    def test_llm_generator_mocked_and_missing_key(self) -> None:
        no_key = OpenAICompatibleLLMGenerator(api_key="")
        with self.assertRaises(RuntimeError):
            no_key.generate_one("banking", random.Random(0))

        def fake_opener(req: object, timeout: int = 30) -> _FakeHTTPResponse:
            return _FakeHTTPResponse(
                {
                    "choices": [
                        {
                            "message": {
                                "content": "Please [ACTION] transfer [/ACTION] [MONEY] 500 rupees [/MONEY] to [PER] Rahul [/PER]."
                            }
                        }
                    ]
                }
            )

        gen = OpenAICompatibleLLMGenerator(
            api_key="test-key",
            base_url="https://mock.local/v1",
            model="mock-model",
            opener=fake_opener,
        )
        out = gen.generate_one("banking", random.Random(0))
        self.assertTrue(validate_tagged_text(out).valid)

    def test_generate_synthetic_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "nested" / "metadata.jsonl"
            summary_path = Path(tmp) / "summary.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.data.generate_synthetic",
                    "--output",
                    str(out_path),
                    "--count",
                    "40",
                    "--seed",
                    "42",
                    "--backend",
                    "template",
                    "--domains",
                    "healthcare",
                    "banking",
                    "--summary-out",
                    str(summary_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            summary = json.loads(proc.stdout)
            self.assertEqual(summary["accepted"], 40)
            self.assertEqual(summary["rejected"], 0)
            self.assertEqual(set(summary["domains"].keys()), {"healthcare", "banking"})
            self.assertTrue(summary_path.is_file())

            lines = [
                json.loads(line)
                for line in out_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(lines), 40)
            for row in lines:
                self.assertTrue(
                    validate_roundtrip(row["text"], row["clean_text"]).valid
                )


class TestTagRealSpeech(unittest.TestCase):
    def test_rule_based_anchor_tagger_roundtrip(self) -> None:
        tagger = RuleBasedAnchorTagger()
        samples = [
            "Call 9876543210 or email rahul.sharma@gmail.com to pay 500 rupees at HDFC Bank in Mumbai tomorrow at 9:30 AM.",
            "Book 2 tickets with IndiGo to Bengaluru on 15th January (Rs. 4500).",
            "Send 2 lakh rupees to Axis Bank before noon on 2027-01-20!",
            "Plain conversational utterance with no anchor entities at all.",
            "Wait  500 rupees  has double spaces around it.",
            'Check "order@acme.co" and confirm 3 units in Delhi.',
        ]
        for s in samples:
            with self.subTest(sample=s):
                tagged = tagger.tag_text(s)
                res = validate_roundtrip(tagged, s, check_whitespace=True)
                self.assertTrue(res.valid, f"Failed for {tagged!r}: {res.errors}")

        tagged_rich = tagger.tag_text(samples[0])
        res_rich = validate_roundtrip(tagged_rich, samples[0])
        tags_found = {t for t, _ in res_rich.spans}
        self.assertTrue(
            {"PHONE", "EMAIL", "MONEY", "ORG", "LOC", "DATE", "TIME", "ACTION"}.issubset(tags_found),
            f"Got tags: {tags_found} in {tagged_rich!r}",
        )

    def test_mocked_llm_tagger_rejects_corrupted_output(self) -> None:
        responses = {
            "Call Rahul tomorrow.": "Call [PER] Rahul [/PER] [DATE] tomorrow [/DATE].",
            "Pay 500 rupees today.": "Pay [MONEY] 500 rupee [/MONEY] today.",  # dropped 's'
            "Book a cab in Pune.": "Book a [UNKNOWN] cab [/UNKNOWN] in Pune.",  # bad tag
        }

        def fake_opener(req: object, timeout: int = 30) -> _FakeHTTPResponse:
            body = json.loads(req.data.decode("utf-8"))  # type: ignore[attr-defined]
            user_text = body["messages"][1]["content"]
            return _FakeHTTPResponse(
                {"choices": [{"message": {"content": responses[user_text]}}]}
            )

        tagger = OpenAICompatibleLLMTagger(
            api_key="test-key",
            base_url="https://mock.local/v1",
            opener=fake_opener,
        )

        with tempfile.TemporaryDirectory() as tmp:
            in_path = Path(tmp) / "in.jsonl"
            out_path = Path(tmp) / "out.jsonl"
            rows = [
                {"id": "r1", "audio_path": "a1.wav", "text": "Call Rahul tomorrow."},
                {"id": "r2", "audio_path": "a2.wav", "clean_text": "Pay 500 rupees today."},
                {"id": "r3", "recording": "a3.wav", "text": "Book a cab in Pune."},
            ]
            in_path.write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )

            summary = tag_real_speech_jsonl(in_path, out_path, tagger)
            self.assertEqual(summary["total"], 3)
            self.assertEqual(summary["accepted"], 1)
            self.assertEqual(summary["rejected"], 2)
            self.assertIn("Roundtrip mismatch", summary["rejection_reasons"])

            out_rows = [
                json.loads(line)
                for line in out_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(out_rows), 1)
            self.assertEqual(out_rows[0]["id"], "r1")
            self.assertEqual(out_rows[0]["audio_path"], "a1.wav")
            self.assertEqual(out_rows[0]["clean_text"], "Call Rahul tomorrow.")

    def test_llm_tagger_missing_key_raises(self) -> None:
        tagger = OpenAICompatibleLLMTagger(api_key="")
        with self.assertRaises(RuntimeError):
            tagger.tag_text("Hello world.")

    def test_tag_real_speech_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            in_path = Path(tmp) / "real.jsonl"
            out_path = Path(tmp) / "tagged.jsonl"
            rows = [
                {
                    "id": "u1",
                    "audio_path": "/audio/u1.wav",
                    "text": "Transfer 1500 rupees to ICICI Bank in Pune by 5 pm tomorrow.",
                },
                {
                    "id": "u2",
                    "recording": "/audio/u2.wav",
                    "clean_text": "Email info@apollo.in or call 98201 44567.",
                },
                {
                    "id": "u3",
                    "audio_path": "/audio/u3.wav",
                    "text": "Should be skipped by --limit 2",
                },
            ]
            in_path.write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )

            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.data.tag_real_speech",
                    "--input",
                    str(in_path),
                    "--output",
                    str(out_path),
                    "--backend",
                    "rule",
                    "--limit",
                    "2",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            summary = json.loads(proc.stdout)
            self.assertEqual(summary["total"], 2)
            self.assertEqual(summary["accepted"], 2)
            self.assertEqual(summary["rejected"], 0)

            out_rows = [
                json.loads(line)
                for line in out_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(out_rows), 2)
            self.assertEqual(out_rows[0]["audio_path"], "/audio/u1.wav")
            self.assertEqual(out_rows[1]["recording"], "/audio/u2.wav")
            for row in out_rows:
                self.assertTrue(
                    validate_roundtrip(row["text"], row["clean_text"]).valid
                )


if __name__ == "__main__":
    unittest.main()
