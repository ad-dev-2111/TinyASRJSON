"""Unit tests for Universal 12-Tag Ontology and strict tag validator (LLD 01)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.common.tags import (
    CLOSE_TAG_SET,
    CLOSE_TO_NAME,
    OPEN_TAG_SET,
    OPEN_TO_NAME,
    TAG_SET,
    TAG_TOKEN_RE,
    UNIVERSAL_TAG_NAMES,
    UNIVERSAL_TAGS,
    normalize_tag_whitespace,
    strip_tags,
)
from src.data.validate_tags import (
    ValidationResult,
    validate_roundtrip,
    validate_tagged_text,
)


class TestOntologyConstants(unittest.TestCase):
    def test_universal_tag_names_exact_order(self) -> None:
        self.assertEqual(
            UNIVERSAL_TAG_NAMES,
            [
                "PER",
                "ORG",
                "LOC",
                "DATE",
                "TIME",
                "MONEY",
                "NUM",
                "PHONE",
                "EMAIL",
                "ITEM",
                "ACTION",
                "MISC",
            ],
        )

    def test_universal_tags_exact_order(self) -> None:
        expected = [
            "[PER]", "[/PER]",
            "[ORG]", "[/ORG]",
            "[LOC]", "[/LOC]",
            "[DATE]", "[/DATE]",
            "[TIME]", "[/TIME]",
            "[MONEY]", "[/MONEY]",
            "[NUM]", "[/NUM]",
            "[PHONE]", "[/PHONE]",
            "[EMAIL]", "[/EMAIL]",
            "[ITEM]", "[/ITEM]",
            "[ACTION]", "[/ACTION]",
            "[MISC]", "[/MISC]",
        ]
        self.assertEqual(UNIVERSAL_TAGS, expected)
        self.assertEqual(len(UNIVERSAL_TAGS), 24)
        self.assertEqual(len(TAG_SET), 24)
        self.assertEqual(len(OPEN_TAG_SET), 12)
        self.assertEqual(len(CLOSE_TAG_SET), 12)
        self.assertTrue(OPEN_TAG_SET.isdisjoint(CLOSE_TAG_SET))
        self.assertEqual(OPEN_TAG_SET | CLOSE_TAG_SET, TAG_SET)
        self.assertEqual(OPEN_TO_NAME["[MONEY]"], "MONEY")
        self.assertEqual(CLOSE_TO_NAME["[/MONEY]"], "MONEY")

    def test_tag_token_regex(self) -> None:
        self.assertEqual(
            TAG_TOKEN_RE.findall("[PER] Rahul [/PER] [per] [UNKNOWN_2] [123]"),
            ["[PER]", "[/PER]", "[per]", "[UNKNOWN_2]"],
        )


class TestStripTags(unittest.TestCase):
    def test_lld_examples(self) -> None:
        self.assertEqual(
            strip_tags("Send [MONEY] 500 rupees [/MONEY]."),
            "Send 500 rupees.",
        )
        self.assertEqual(
            strip_tags("Call [PER] Rahul [/PER] tomorrow."),
            "Call Rahul tomorrow.",
        )

    def test_tight_tags(self) -> None:
        self.assertEqual(
            strip_tags("Send [MONEY]500 rupees[/MONEY]."),
            "Send 500 rupees.",
        )

    def test_preserves_punctuation_spacing_outside_tags(self) -> None:
        self.assertEqual(
            strip_tags("Send [MONEY] 500 rupees [/MONEY] ."),
            "Send 500 rupees .",
        )
        self.assertEqual(
            strip_tags("a [PER] Rahul [/PER] , ok"),
            "a Rahul , ok",
        )
        self.assertEqual(
            strip_tags("([PER] Rahul [/PER])"),
            "(Rahul)",
        )
        self.assertEqual(
            strip_tags("( [PER] Rahul [/PER] )"),
            "( Rahul )",
        )
        self.assertEqual(
            strip_tags('"[PER] Rahul [/PER]"'),
            '"Rahul"',
        )

    def test_preserves_unrelated_double_spaces_and_unknown_tags(self) -> None:
        self.assertEqual(
            strip_tags("a  b [PER] Rahul [/PER] c  d"),
            "a  b Rahul c  d",
        )
        self.assertEqual(
            strip_tags("keep [FOO] bar [/FOO] and [PER] Rahul [/PER]"),
            "keep [FOO] bar [/FOO] and Rahul",
        )

    def test_start_end_and_consecutive_tags(self) -> None:
        self.assertEqual(strip_tags("[PER] Rahul [/PER]"), "Rahul")
        self.assertEqual(
            strip_tags("[PER] Rahul [/PER] [ORG] Acme [/ORG]"),
            "Rahul Acme",
        )
        self.assertEqual(
            strip_tags("[PER]Rahul[/PER] [ORG]Acme[/ORG]"),
            "Rahul Acme",
        )
        self.assertEqual(strip_tags("foo [PER] [/PER] bar"), "foo bar")
        self.assertEqual(strip_tags("foo [PER] [/PER]."), "foo.")
        self.assertEqual(strip_tags(""), "")
        self.assertEqual(strip_tags("plain text"), "plain text")

    def test_multiline(self) -> None:
        self.assertEqual(
            strip_tags("line1\n[PER] Rahul [/PER]\nline3"),
            "line1\nRahul\nline3",
        )


class TestNormalizeTagWhitespace(unittest.TestCase):
    def test_normalizes_outer_and_inner_double_spaces(self) -> None:
        self.assertEqual(
            normalize_tag_whitespace("Call  [PER]  Rahul  [/PER] ."),
            "Call [PER] Rahul [/PER].",
        )
        self.assertEqual(
            normalize_tag_whitespace("Call[PER] Rahul [/PER]today."),
            "Call [PER] Rahul [/PER] today.",
        )
        self.assertEqual(
            normalize_tag_whitespace("[PER] Rahul [/PER]  [ORG] Acme [/ORG]"),
            "[PER] Rahul [/PER] [ORG] Acme [/ORG]",
        )
        self.assertEqual(
            normalize_tag_whitespace("[PER]Rahul[/PER][ORG]Acme[/ORG]"),
            "[PER]Rahul[/PER] [ORG]Acme[/ORG]",
        )

    def test_opening_and_closing_punctuation(self) -> None:
        self.assertEqual(
            normalize_tag_whitespace("( [PER] Rahul [/PER] )"),
            "([PER] Rahul [/PER])",
        )
        self.assertEqual(
            normalize_tag_whitespace('"[PER] Rahul [/PER]"'),
            '"[PER] Rahul [/PER]"',
        )
        self.assertEqual(
            normalize_tag_whitespace('"Hello" [PER] Rahul [/PER]'),
            '"Hello" [PER] Rahul [/PER]',
        )
        self.assertEqual(
            normalize_tag_whitespace("  [PER] Rahul [/PER]  "),
            "[PER] Rahul [/PER]",
        )

    def test_preserves_tight_and_single_space_inside(self) -> None:
        self.assertEqual(
            normalize_tag_whitespace("Send [MONEY]500 rupees[/MONEY]."),
            "Send [MONEY]500 rupees[/MONEY].",
        )
        self.assertEqual(
            normalize_tag_whitespace("Send [MONEY] 500 rupees [/MONEY]."),
            "Send [MONEY] 500 rupees [/MONEY].",
        )

    def test_idempotent_and_valid(self) -> None:
        samples = [
            "Call  [PER]  Rahul  [/PER] , at[TIME] 5 pm [/TIME]!",
            "Pay[MONEY]500[/MONEY]to[PER]Amit[/PER]today.",
            'He said "[PER] Dr. Verma [/PER]" at ( [ORG] City Clinic [/ORG] ).',
            "  [LOC] Bengaluru [/LOC]  [DATE] tomorrow [/DATE]  ",
        ]
        for s in samples:
            norm = normalize_tag_whitespace(s)
            self.assertEqual(normalize_tag_whitespace(norm), norm)
            res = validate_tagged_text(norm, check_whitespace=True)
            self.assertTrue(res.valid, f"Failed for {norm!r}: {res.errors}")


class TestValidateTaggedText(unittest.TestCase):
    def test_valid_lld_and_hld_examples(self) -> None:
        cases = [
            (
                "Please pay [MONEY] 500 rupees [/MONEY].",
                "Please pay 500 rupees.",
                [("MONEY", "500 rupees")],
            ),
            (
                "Please pay [MONEY]500 rupees[/MONEY].",
                "Please pay 500 rupees.",
                [("MONEY", "500 rupees")],
            ),
            (
                "[PER] Rahul [/PER] works at [ORG] Acme Corp [/ORG] in [LOC] Mumbai [/LOC].",
                "Rahul works at Acme Corp in Mumbai.",
                [("PER", "Rahul"), ("ORG", "Acme Corp"), ("LOC", "Mumbai")],
            ),
            (
                "Meet on [DATE] Monday [/DATE] at [TIME] 9:30 AM [/TIME], call [PHONE] 9876543210 [/PHONE]!",
                "Meet on Monday at 9:30 AM, call 9876543210!",
                [("DATE", "Monday"), ("TIME", "9:30 AM"), ("PHONE", "9876543210")],
            ),
            (
                "Email [EMAIL] a@b.com [/EMAIL] to [ACTION] book [/ACTION] [NUM] 2 [/NUM] [ITEM] tickets [/ITEM] ([MISC] VIP [/MISC])",
                "Email a@b.com to book 2 tickets (VIP)",
                [
                    ("EMAIL", "a@b.com"),
                    ("ACTION", "book"),
                    ("NUM", "2"),
                    ("ITEM", "tickets"),
                    ("MISC", "VIP"),
                ],
            ),
            (
                "Plain transcript without entities.",
                "Plain transcript without entities.",
                [],
            ),
        ]
        for text, expected_clean, expected_spans in cases:
            with self.subTest(text=text):
                res = validate_tagged_text(text)
                self.assertIsInstance(res, ValidationResult)
                self.assertTrue(res.valid, res.errors)
                self.assertEqual(res.errors, [])
                self.assertEqual(res.clean_text, expected_clean)
                self.assertEqual(res.spans, expected_spans)

    def test_start_and_end_of_string_tags(self) -> None:
        res = validate_tagged_text("[PER] Rahul [/PER]")
        self.assertTrue(res.valid, res.errors)
        self.assertEqual(res.clean_text, "Rahul")
        self.assertEqual(res.spans, [("PER", "Rahul")])

        res2 = validate_tagged_text("[DATE] Tomorrow [/DATE] is [LOC] Pune [/LOC]")
        self.assertTrue(res2.valid, res2.errors)
        self.assertEqual(res2.clean_text, "Tomorrow is Pune")
        self.assertEqual(res2.spans, [("DATE", "Tomorrow"), ("LOC", "Pune")])

    def test_punctuation_after_close_tag(self) -> None:
        for punct in [".", ",", "!", "?", ";", ":", ")", '"']:
            text = f"Check [ITEM] order [/ITEM]{punct}"
            res = validate_tagged_text(text)
            self.assertTrue(res.valid, f"punct={punct!r}: {res.errors}")

    def test_quoted_and_parenthesized_spans(self) -> None:
        res = validate_tagged_text('He called "[PER] Rahul [/PER]" yesterday.')
        self.assertTrue(res.valid, res.errors)
        self.assertEqual(res.clean_text, 'He called "Rahul" yesterday.')

        res2 = validate_tagged_text('"Hello" [PER] Rahul [/PER]')
        self.assertTrue(res2.valid, res2.errors)

    def test_rejects_empty_and_whitespace_only_text(self) -> None:
        for bad in ["", "   ", "\t\n"]:
            res = validate_tagged_text(bad)
            self.assertFalse(res.valid)
            self.assertTrue(len(res.errors) >= 1)

    def test_rejects_unknown_and_wrong_case_tags(self) -> None:
        res = validate_tagged_text("Hello [PERSON] Rahul [/PERSON].")
        self.assertFalse(res.valid)
        self.assertTrue(any("Unknown" in e for e in res.errors), res.errors)

        res2 = validate_tagged_text("Hello [per] Rahul [/per].")
        self.assertFalse(res2.valid)
        self.assertTrue(any("[per]" in e for e in res2.errors), res2.errors)

    def test_rejects_nested_tags(self) -> None:
        res = validate_tagged_text("[ORG] [PER] Dr. Verma [/PER] Clinic [/ORG]")
        self.assertFalse(res.valid)
        self.assertTrue(any("Nested" in e for e in res.errors), res.errors)

    def test_rejects_unclosed_orphan_and_mismatched_tags(self) -> None:
        unclosed = validate_tagged_text("Call [PER] Rahul tomorrow.")
        self.assertFalse(unclosed.valid)
        self.assertTrue(any("Unclosed" in e for e in unclosed.errors), unclosed.errors)

        orphan = validate_tagged_text("Call Rahul [/PER] tomorrow.")
        self.assertFalse(orphan.valid)
        self.assertTrue(any("Orphan" in e for e in orphan.errors), orphan.errors)

        mismatch = validate_tagged_text("Call [PER] Rahul [/ORG] tomorrow.")
        self.assertFalse(mismatch.valid)
        self.assertTrue(any("Mismatched" in e for e in mismatch.errors), mismatch.errors)

    def test_rejects_empty_spans(self) -> None:
        for bad in ["Call [PER] [/PER] now.", "Call [PER][/PER] now."]:
            res = validate_tagged_text(bad)
            self.assertFalse(res.valid)
            self.assertTrue(any("Empty" in e for e in res.errors), res.errors)

    def test_whitespace_checks(self) -> None:
        bad_cases = [
            "Call[PER] Rahul [/PER] now.",
            "Call [PER] Rahul [/PER]now.",
            "Call  [PER] Rahul [/PER] now.",
            "Call [PER] Rahul [/PER]  now.",
            "Call [PER]  Rahul [/PER] now.",
            "Call [PER] Rahul  [/PER] now.",
            "[PER]Rahul[/PER][ORG]Acme[/ORG]",
            "Call\t[PER] Rahul [/PER] now.",
        ]
        for text in bad_cases:
            with self.subTest(text=text):
                strict_res = validate_tagged_text(text, check_whitespace=True)
                self.assertFalse(strict_res.valid, f"Expected failure for {text!r}")
                relaxed_res = validate_tagged_text(text, check_whitespace=False)
                self.assertTrue(relaxed_res.valid, relaxed_res.errors)

    def test_validate_roundtrip(self) -> None:
        ok = validate_roundtrip(
            "Pay [MONEY] 500 rupees [/MONEY] to [PER] Rahul [/PER].",
            "Pay 500 rupees to Rahul.",
        )
        self.assertTrue(ok.valid, ok.errors)

        bad = validate_roundtrip(
            "Pay [MONEY] 500 rupee [/MONEY] to [PER] Rahul [/PER].",
            "Pay 500 rupees to Rahul.",
        )
        self.assertFalse(bad.valid)
        self.assertTrue(any("Roundtrip mismatch" in e for e in bad.errors), bad.errors)

        # Invalid tag structure fails roundtrip even if clean_text matches.
        bad_ws = validate_roundtrip(
            "Pay[MONEY] 500 rupees [/MONEY].",
            "Pay 500 rupees.",
            check_whitespace=True,
        )
        self.assertFalse(bad_ws.valid)


class TestValidateTagsCLI(unittest.TestCase):
    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "src.data.validate_tags", *args],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_cli_valid_and_invalid_and_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            valid_path = Path(tmp) / "valid.jsonl"
            valid_rows = [
                {
                    "text": "Send [MONEY] 500 rupees [/MONEY] to [PER] Rahul [/PER].",
                    "clean_text": "Send 500 rupees to Rahul.",
                },
                {
                    "text": "Meet at [TIME] 6 pm [/TIME].",
                    "clean_text": "Meet at 6 pm.",
                },
            ]
            valid_path.write_text(
                "\n".join(json.dumps(r) for r in valid_rows) + "\n",
                encoding="utf-8",
            )

            proc = self._run_cli(str(valid_path), "--strict")
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            summary = json.loads(proc.stdout)
            self.assertEqual(summary["total"], 2)
            self.assertEqual(summary["valid"], 2)
            self.assertEqual(summary["invalid"], 0)
            self.assertEqual(summary["roundtrip_checked"], 2)
            self.assertEqual(
                summary["tag_counts"], {"MONEY": 1, "PER": 1, "TIME": 1}
            )

            # Invalid file with whitespace issue, missing clean_key, and bad tag.
            mixed_path = Path(tmp) / "mixed.jsonl"
            mixed_rows = [
                {"tagged": "Call[PER] Rahul [/PER] now.", "raw": "Call Rahul now."},
                {"tagged": "Hello [ORG] Acme [/ORG]."},
            ]
            mixed_path.write_text(
                "\n".join(json.dumps(r) for r in mixed_rows) + "\n",
                encoding="utf-8",
            )

            proc_fail = self._run_cli(
                str(mixed_path),
                "--text-key", "tagged",
                "--clean-key", "raw",
                "--strict",
            )
            self.assertEqual(proc_fail.returncode, 1)
            fail_summary = json.loads(proc_fail.stdout)
            self.assertEqual(fail_summary["invalid"], 2)

            proc_relaxed = self._run_cli(
                str(mixed_path),
                "--text-key", "tagged",
                "--clean-key", "raw",
                "--no-whitespace-check",
            )
            self.assertEqual(proc_relaxed.returncode, 0, proc_relaxed.stdout)
            relaxed_summary = json.loads(proc_relaxed.stdout)
            self.assertEqual(relaxed_summary["valid"], 2)
            self.assertEqual(relaxed_summary["roundtrip_checked"], 1)


if __name__ == "__main__":
    unittest.main()
