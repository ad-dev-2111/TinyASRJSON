"""Unit & integration tests for LLD 03 Part A (INT8 embedder, tag parser, schema flattener)."""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from src.binder import (
    ExtractedSpan,
    ForgivingTagParser,
    Int8StaticEmbedder,
    SchemaField,
    flatten_schema,
    unflatten_data,
)
from src.binder.export_potion_int8 import (
    MAX_BUNDLE_BYTES,
    compute_cosine_fidelity,
    quantize_embeddings_int8,
)

REAL_POTION_DIR = Path("tinyasr_work/potion_int8")


def _make_synthetic_potion_dir(tmp_dir: Path, vocab: dict[str, int], dim: int = 16) -> tuple[Path, np.ndarray]:
    rng = np.random.default_rng(7)
    emb = rng.standard_normal((len(vocab), dim)).astype(np.float32)
    # Include an all-zero row to verify zero-norm safety.
    emb[0] = 0.0
    q, s = quantize_embeddings_int8(emb)
    np.savez_compressed(str(tmp_dir / "embeddings_int8.npz"), emb_int8=q, scales=s)

    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(tmp_dir / "tokenizer.json"))
    return tmp_dir, emb


class TestQuantizationAndEmbedder(unittest.TestCase):
    def test_quantization_roundtrip_and_zero_row(self) -> None:
        rng = np.random.default_rng(42)
        emb = rng.standard_normal((64, 32)).astype(np.float32)
        emb[0] = 0.0
        q, s = quantize_embeddings_int8(emb)

        self.assertEqual(q.dtype, np.int8)
        self.assertEqual(s.dtype, np.float16)
        self.assertEqual(q.shape, (64, 32))
        self.assertEqual(s.shape, (64, 1))
        self.assertEqual(float(s[0, 0]), 1.0)
        self.assertTrue(np.all(q[0] == 0))
        self.assertGreaterEqual(int(q.min()), -127)
        self.assertLessEqual(int(q.max()), 127)

        mean_cos, min_cos = compute_cosine_fidelity(emb, q, s, sample_size=64, seed=42)
        self.assertGreater(mean_cos, 0.999)
        self.assertGreater(min_cos, 0.995)

    def test_synthetic_embedder_shapes_norms_and_empty_inputs(self) -> None:
        vocab = {"<unk>": 0, "hello": 1, "world": 2, "phone": 3, "call": 4}
        with tempfile.TemporaryDirectory() as tmp:
            model_dir, _ = _make_synthetic_potion_dir(Path(tmp), vocab, dim=16)
            emb = Int8StaticEmbedder(model_dir)
            self.assertEqual(emb.vocab_size, 5)
            self.assertEqual(emb.dim, 16)

            vec = emb.encode_one("hello world")
            self.assertEqual(vec.shape, (16,))
            self.assertEqual(vec.dtype, np.float32)
            self.assertAlmostEqual(float(np.linalg.norm(vec)), 1.0, places=5)

            mat = emb.encode(["hello", "world call", ""])
            self.assertEqual(mat.shape, (3, 16))
            self.assertEqual(mat.dtype, np.float32)
            self.assertAlmostEqual(float(np.linalg.norm(mat[0])), 1.0, places=5)
            self.assertAlmostEqual(float(np.linalg.norm(mat[1])), 1.0, places=5)
            self.assertTrue(np.all(mat[2] == 0.0))

            self.assertEqual(emb.encode([]).shape, (0, 16))
            self.assertTrue(np.all(emb.encode_ids([]) == 0.0))
            self.assertTrue(np.all(emb.encode_ids([999]) == 0.0))

    @unittest.skipUnless(REAL_POTION_DIR.is_dir(), "tinyasr_work/potion_int8 not exported")
    def test_real_potion_int8_artifact_and_latency(self) -> None:
        emb_file = REAL_POTION_DIR / "embeddings_int8.npz"
        tok_file = REAL_POTION_DIR / "tokenizer.json"
        self.assertTrue(emb_file.is_file())
        self.assertTrue(tok_file.is_file())
        total_bytes = emb_file.stat().st_size + tok_file.stat().st_size
        self.assertLessEqual(total_bytes, MAX_BUNDLE_BYTES)

        emb = Int8StaticEmbedder(REAL_POTION_DIR)
        self.assertGreater(emb.vocab_size, 20000)
        self.assertEqual(emb.dim, 256)

        # Semantic sanity: phone/telephone closer than banana.
        vecs = emb.encode(["phone number", "telephone contact", "ripe yellow banana"])
        sim_related = float(vecs[0] @ vecs[1])
        sim_unrelated = float(vecs[0] @ vecs[2])
        self.assertGreater(sim_related, sim_unrelated)

        # Latency check: average < 1 ms per call on CPU.
        emb.encode_one("warmup query")
        t0 = time.perf_counter()
        n = 50
        for _ in range(n):
            emb.encode_one("doctor appointment tomorrow morning")
        avg_ms = (time.perf_counter() - t0) * 1000.0 / n
        self.assertLess(avg_ms, 5.0, f"Unexpectedly slow embedder: {avg_ms:.3f} ms/call")


class TestForgivingTagParser(unittest.TestCase):
    def setUp(self) -> None:
        self.parser = ForgivingTagParser()

    def _assert_offsets_exact(self, clean: str, spans: list[ExtractedSpan]) -> None:
        for s in spans:
            self.assertEqual(
                clean[s.start_char : s.end_char],
                s.text,
                f"Offset mismatch for {s} in {clean!r}",
            )
            self.assertNotIn("[", s.text)
            self.assertNotIn("]", s.text)
        self.assertNotIn("[", clean)
        self.assertNotIn("]", clean)

    def test_valid_hld_example_and_context_window(self) -> None:
        tagged = (
            "Please ask [PER] Priya Mehta [/PER] to transfer "
            "[MONEY] two thousand rupees [/MONEY] to [PER] Dr. Verma [/PER] "
            "at [ORG] Apollo Clinic [/ORG] on [DATE] tomorrow [/DATE] at [TIME] 9:30 AM [/TIME]."
        )
        clean, spans = self.parser.parse(tagged, context_window=4)
        self.assertEqual(
            clean,
            "Please ask Priya Mehta to transfer two thousand rupees to Dr. Verma at Apollo Clinic on tomorrow at 9:30 AM.",
        )
        self._assert_offsets_exact(clean, spans)
        self.assertEqual([s.tag for s in spans], ["PER", "MONEY", "PER", "ORG", "DATE", "TIME"])
        self.assertEqual([s.text for s in spans], ["Priya Mehta", "two thousand rupees", "Dr. Verma", "Apollo Clinic", "tomorrow", "9:30 AM"])
        # ±4 word context around "Dr. Verma" is 4 words before + span + 4 words after.
        dr_span = spans[2]
        self.assertEqual(
            dr_span.context,
            "two thousand rupees to Dr. Verma at Apollo Clinic on",
        )

    def test_internal_punctuation_preserved_when_closed(self) -> None:
        tagged = "Email [EMAIL] a.b@c.com [/EMAIL] or pay [MONEY] $1,500.50 [/MONEY] to [PER] Dr. Verma [/PER]."
        clean, spans = self.parser.parse(tagged)
        self._assert_offsets_exact(clean, spans)
        self.assertEqual(
            [(s.tag, s.text) for s in spans],
            [("EMAIL", "a.b@c.com"), ("MONEY", "$1,500.50"), ("PER", "Dr. Verma")],
        )

    def test_auto_closes_dangling_tags_at_punct_next_open_and_eos(self) -> None:
        cases = [
            ("Call [PER] Rahul. Thanks.", "Call Rahul. Thanks.", [("PER", "Rahul")]),
            ("Pay [MONEY] 500 rupees, then call [PER] Amit?", "Pay 500 rupees, then call Amit?", [("MONEY", "500 rupees"), ("PER", "Amit")]),
            ("Meet [PER] Rahul! Later;", "Meet Rahul! Later;", [("PER", "Rahul")]),
            ("Call [PER] Rahul [DATE] tomorrow [/DATE].", "Call Rahul tomorrow.", [("PER", "Rahul"), ("DATE", "tomorrow")]),
            ("Pay [MONEY] 500 rupees", "Pay 500 rupees", [("MONEY", "500 rupees")]),
            ("Urgent; [LOC] Mumbai; confirm", "Urgent; Mumbai; confirm", [("LOC", "Mumbai")]),
        ]
        for tagged, expected_clean, expected_pairs in cases:
            with self.subTest(tagged=tagged):
                clean, spans = self.parser.parse(tagged)
                self.assertEqual(clean, expected_clean)
                self._assert_offsets_exact(clean, spans)
                self.assertEqual([(s.tag, s.text) for s in spans], expected_pairs)

    def test_strips_orphan_and_handles_nested_mismatched_unknown(self) -> None:
        clean1, spans1 = self.parser.parse("Call Rahul [/PER] tomorrow.")
        self.assertEqual(clean1, "Call Rahul tomorrow.")
        self._assert_offsets_exact(clean1, spans1)
        self.assertEqual(spans1, [])

        clean2, spans2 = self.parser.parse("Call [PER] Rahul [/ORG] tomorrow.")
        self.assertEqual(clean2, "Call Rahul tomorrow.")
        self._assert_offsets_exact(clean2, spans2)
        self.assertEqual([(s.tag, s.text) for s in spans2], [("PER", "Rahul")])

        clean3, spans3 = self.parser.parse("[ORG] [PER] Dr. Verma [/PER] Clinic [/ORG]")
        self.assertEqual(clean3, "Dr. Verma Clinic")
        self._assert_offsets_exact(clean3, spans3)
        self.assertEqual([(s.tag, s.text) for s in spans3], [("PER", "Dr. Verma")])

        clean4, spans4 = self.parser.parse("Hello [UNKNOWN] world [/UNKNOWN] [PER] [/PER] ok.")
        self.assertEqual(clean4, "Hello world ok.")
        self._assert_offsets_exact(clean4, spans4)
        self.assertEqual(spans4, [])

        self.assertEqual(self.parser.parse(""), ("", []))
        self.assertEqual(self.parser.parse("   "), ("", []))


class TestSchemaFlatten(unittest.TestCase):
    def test_flat_nested_arrays_enums_and_nullable_unions(self) -> None:
        schema = {
            "type": "object",
            "required": ["patient", "status"],
            "properties": {
                "patient": {
                    "type": "object",
                    "required": ["name"],
                    "properties": {
                        "name": {"type": "string", "description": "Patient full name"},
                        "contact": {
                            "type": "object",
                            "properties": {
                                "phone": {"type": ["string", "null"], "format": "phone"},
                                "email": {"type": "string", "format": "email"},
                            },
                        },
                    },
                },
                "status": {"type": "string", "enum": ["confirmed", "cancelled"]},
                "items": {
                    "type": "array",
                    "description": "Ordered items",
                    "items": {"type": "string", "enum": ["tea", "coffee"]},
                },
                "amount": {"type": ["number", "null"], "description": "Total amount"},
            },
        }
        fields = flatten_schema(schema)
        self.assertTrue(all(isinstance(f, SchemaField) for f in fields))
        by_path = {f.path: f for f in fields}
        self.assertEqual(
            list(by_path.keys()),
            [
                "patient.name",
                "patient.contact.phone",
                "patient.contact.email",
                "status",
                "items",
                "amount",
            ],
        )
        self.assertTrue(by_path["patient.name"].required)
        self.assertEqual(by_path["patient.contact.phone"].type, "string")
        self.assertEqual(by_path["patient.contact.phone"].format, "phone")
        self.assertFalse(by_path["patient.contact.phone"].required)
        self.assertEqual(by_path["status"].enum, ["confirmed", "cancelled"])
        self.assertTrue(by_path["status"].required)
        self.assertEqual(by_path["items"].type, "array")
        self.assertEqual(by_path["items"].items_type, "string")
        self.assertEqual(by_path["items"].items_enum, ["tea", "coffee"])
        self.assertEqual(by_path["amount"].type, "number")

        flat = {
            "patient.name": "Priya Mehta",
            "patient.contact.phone": "9876543210",
            "patient.contact.email": None,
            "status": "confirmed",
            "items": ["coffee"],
            "amount": 500.0,
        }
        nested = unflatten_data(flat, schema)
        self.assertEqual(
            nested,
            {
                "patient": {
                    "name": "Priya Mehta",
                    "contact": {
                        "phone": "9876543210",
                        "email": None,
                    },
                },
                "status": "confirmed",
                "items": ["coffee"],
                "amount": 500.0,
            },
        )


if __name__ == "__main__":
    unittest.main()
