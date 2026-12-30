"""Unit and integration tests for LLD 03 Part B coercer, extractor, and tuner."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from src.binder.coercer import coerce_value, parse_spoken_number
from src.binder.embedder import Int8StaticEmbedder
from src.binder.extractor import (
    DEFAULT_FALLBACK_THRESHOLD,
    DEFAULT_THRESHOLD,
    PRIOR_MATCH,
    PRIOR_MISMATCH,
    VoiceSchemaExtractor,
    generate_untagged_ngrams,
    type_compatibility_prior,
)
from src.binder.schema_flatten import SchemaField
from src.binder.tag_parser import ExtractedSpan
from src.binder.tune_thresholds import build_50_schema_dev_set

REAL_POTION_DIR = Path("tinyasr_work/potion_int8")


class _KeywordFakeEmbedder:
    """Deterministic orthogonal-concept fake embedder for unit tests."""

    def __init__(self, concepts: list[tuple[str, ...]]) -> None:
        self.concepts = concepts
        self._dim = len(concepts)

    @property
    def dim(self) -> int:
        return self._dim

    def encode_one(self, text: str) -> np.ndarray:
        lower = text.lower()
        vec = np.zeros(self._dim, dtype=np.float32)
        for i, keys in enumerate(self.concepts):
            score = sum(1.0 for k in keys if k in lower)
            vec[i] = score
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec /= norm
        return vec

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        return np.stack([self.encode_one(t) for t in texts], axis=0)


class TestSpokenNumberAndCoercer(unittest.TestCase):
    def test_parse_spoken_number_variants(self) -> None:
        cases = [
            ("2,500", 2500, int),
            ("$50.75", 50.75, float),
            ("-42", -42, int),
            ("₹1,50,000", 150000, int),
            ("two thousand rupees", 2000, int),
            ("one lakh fifty thousand", 150000, int),
            ("two crore", 20000000, int),
            ("3.5 lakh", 350000, int),
            ("3.5 crore", 35000000, int),
            ("three", 3, int),
            ("minus forty-two", -42, int),
            ("five point two five", 5.25, float),
            ("two point five million", 2500000, int),
            ("twelve thousand dollars.", 12000, int),
            ("12.5k", 12500, int),
        ]
        for raw, expected, expected_type in cases:
            with self.subTest(raw=raw):
                got = parse_spoken_number(raw)
                self.assertEqual(got, expected)
                self.assertIsInstance(got, expected_type)

    def test_parse_spoken_number_unparseable(self) -> None:
        for raw in ("", "   ", "tomorrow", "call rahul", "not a number"):
            with self.subTest(raw=raw):
                self.assertIsNone(parse_spoken_number(raw))

    def test_coerce_types(self) -> None:
        int_field = SchemaField(path="qty", type="integer", description="", format="")
        num_field = SchemaField(path="amount", type="number", description="", format="")
        bool_field = SchemaField(path="confirmed", type="boolean", description="", format="")
        str_field = SchemaField(path="name", type="string", description="", format="")
        enum_field = SchemaField(
            path="tier",
            type="string",
            description="",
            format="",
            enum=["express", "standard", "economy"],
        )

        self.assertEqual(coerce_value("three", int_field), 3)
        self.assertIsInstance(coerce_value("three", int_field), int)
        self.assertIsNone(coerce_value("invalid", int_field))

        self.assertEqual(coerce_value("$50.75", num_field), 50.75)
        self.assertIsInstance(coerce_value("2,500", num_field), float)
        self.assertIsNone(coerce_value("hello", num_field))

        self.assertIs(coerce_value("Yes, confirm", bool_field), True)
        self.assertIs(coerce_value("please cancel", bool_field), False)
        self.assertIsNone(coerce_value("maybe later", bool_field))
        self.assertIsNone(coerce_value("yes no", bool_field))

        self.assertEqual(coerce_value("  Priya Mehta  ", str_field), "Priya Mehta")

        fake_emb = _KeywordFakeEmbedder(
            [
                ("express", "urgent", "fast"),
                ("standard", "regular", "normal"),
                ("economy", "cheap", "budget"),
            ]
        )
        self.assertEqual(coerce_value("urgent delivery", enum_field, embedder=fake_emb), "express")
        self.assertEqual(coerce_value("EXPRESS", enum_field, embedder=None), "express")
        self.assertEqual(coerce_value("standard shipping", enum_field, embedder=None), "standard")
        self.assertIsNone(coerce_value("unknown mode", enum_field, embedder=None))

        arr_int = SchemaField(
            path="counts", type="array", description="", format="", items_type="integer"
        )
        self.assertEqual(coerce_value("five", arr_int), 5)


class TestExtractor(unittest.TestCase):
    def test_type_compatibility_prior(self) -> None:
        num = SchemaField("amount", "number", "", "")
        integer = SchemaField("qty", "integer", "", "")
        date = SchemaField("d", "string", "", "date")
        time_f = SchemaField("t", "string", "", "time")
        email = SchemaField("e", "string", "", "email")
        phone = SchemaField("p", "string", "", "phone")
        generic = SchemaField("note", "string", "", "")

        self.assertEqual(type_compatibility_prior(num, "MONEY"), PRIOR_MATCH)
        self.assertEqual(type_compatibility_prior(integer, "NUM"), PRIOR_MATCH)
        self.assertEqual(type_compatibility_prior(num, "PER"), PRIOR_MISMATCH)
        self.assertEqual(type_compatibility_prior(date, "DATE"), PRIOR_MATCH)
        self.assertEqual(type_compatibility_prior(date, "TIME"), PRIOR_MISMATCH)
        self.assertEqual(type_compatibility_prior(time_f, "TIME"), PRIOR_MATCH)
        self.assertEqual(type_compatibility_prior(email, "EMAIL"), PRIOR_MATCH)
        self.assertEqual(type_compatibility_prior(phone, "PHONE"), PRIOR_MATCH)
        self.assertEqual(type_compatibility_prior(generic, "PER"), 0.0)
        self.assertEqual(type_compatibility_prior(generic, "ORG"), 0.0)

    def test_hungarian_disambiguation_patient_vs_doctor(self) -> None:
        fake_emb = _KeywordFakeEmbedder(
            [
                ("patient", "appointment for", "priya"),
                ("doctor", "physician", "with doctor", "dr."),
                ("date", "monday"),
                ("time", "10 am"),
            ]
        )
        extractor = VoiceSchemaExtractor(
            fake_emb,
            threshold=DEFAULT_THRESHOLD,
            fallback_threshold=DEFAULT_FALLBACK_THRESHOLD,
            use_hungarian=True,
        )
        tagged = (
            "Book appointment for [PER] Priya Mehta [/PER] "
            "with doctor [PER] Dr. Verma [/PER] on [DATE] next Monday [/DATE] at [TIME] 10 AM [/TIME]."
        )
        schema = {
            "type": "object",
            "properties": {
                "patient_name": {"type": "string", "description": "patient name"},
                "doctor_name": {"type": "string", "description": "doctor physician name"},
                "date": {"type": "string", "format": "date", "description": "date"},
                "time": {"type": "string", "format": "time", "description": "time"},
            },
        }
        res = extractor.extract(tagged, schema, enable_fallback=False)
        self.assertEqual(res["data"]["patient_name"], "Priya Mehta")
        self.assertEqual(res["data"]["doctor_name"], "Dr. Verma")
        self.assertEqual(res["data"]["date"], "next Monday")
        self.assertEqual(res["data"]["time"], "10 AM")
        self.assertEqual(len(res["raw_spans"]), 4)

    def test_arrays_and_nested_schema_roundtrip(self) -> None:
        fake_emb = _KeywordFakeEmbedder(
            [
                ("food", "dishes", "item", "dosa", "coffee"),
                ("name", "customer", "per"),
                ("phone", "contact"),
                ("total", "cost", "money"),
            ]
        )
        extractor = VoiceSchemaExtractor(fake_emb, threshold=0.25)
        tagged = (
            "Order item [ITEM] masala dosa [/ITEM] and item [ITEM] filter coffee [/ITEM] "
            "for [PER] Rohan [/PER] phone [PHONE] 9876543210 [/PHONE] total [MONEY] 250 rupees [/MONEY]."
        )
        schema = {
            "type": "object",
            "properties": {
                "items": {"type": "array", "items": {"type": "string"}, "description": "food dishes item"},
                "user": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "customer name"},
                        "phone": {"type": "string", "format": "phone", "description": "contact phone"},
                    },
                },
                "total": {"type": "number", "description": "total cost"},
            },
        }
        res = extractor.extract(tagged, schema, enable_fallback=False)
        self.assertEqual(res["data"]["items"], ["masala dosa", "filter coffee"])
        self.assertEqual(res["data"]["user"], {"name": "Rohan", "phone": "9876543210"})
        self.assertEqual(res["data"]["total"], 250.0)

    def test_untagged_ngram_fallback_and_type_guard(self) -> None:
        fake_emb = _KeywordFakeEmbedder(
            [
                ("priority", "urgent"),
                ("count", "seats", "integer"),
                ("per", "rahul"),
            ]
        )
        extractor = VoiceSchemaExtractor(fake_emb, threshold=0.28, fallback_threshold=0.45)
        schema = {
            "type": "object",
            "properties": {
                "customer": {"type": "string", "description": "per"},
                "priority": {"type": "string", "description": "priority level"},
                "seat_count": {"type": "integer", "description": "count seats"},
            },
        }
        tagged = "Send urgent message to [PER] Rahul [/PER] seats today."
        # With fallback disabled, untagged fields stay None.
        no_fb = extractor.extract(tagged, schema, enable_fallback=False)
        self.assertEqual(no_fb["data"]["customer"], "Rahul")
        self.assertIsNone(no_fb["data"]["priority"])
        self.assertIsNone(no_fb["data"]["seat_count"])

        # With fallback enabled, 'urgent' matches priority while non-numeric 'seats'
        # fails integer coercion and remains None.
        with_fb = extractor.extract(tagged, schema, enable_fallback=True)
        self.assertEqual(with_fb["data"]["priority"], "urgent")
        self.assertIsNone(with_fb["data"]["seat_count"])

        ngrams = generate_untagged_ngrams(
            "Send urgent message to Rahul seats.",
            [ExtractedSpan(tag="PER", text="Rahul", start_char=23, end_char=28, context="")],
        )
        self.assertIn("urgent", ngrams)
        self.assertNotIn("Rahul", ngrams)
        self.assertNotIn("to", ngrams)

    def test_50_schema_dev_set_size(self) -> None:
        cases = build_50_schema_dev_set()
        self.assertEqual(len(cases), 50)
        self.assertEqual(len({c.case_id for c in cases}), 50)

    @unittest.skipIf(not REAL_POTION_DIR.is_dir(), "tinyasr_work/potion_int8 not exported")
    def test_real_potion_hld_section_6_walkthrough(self) -> None:
        embedder = Int8StaticEmbedder(REAL_POTION_DIR)
        extractor = VoiceSchemaExtractor(
            embedder,
            threshold=DEFAULT_THRESHOLD,
            fallback_threshold=DEFAULT_FALLBACK_THRESHOLD,
        )
        tagged = (
            "Please [ACTION] transfer [/ACTION] [MONEY] two thousand rupees [/MONEY] "
            "to [PER] Rahul Sharma [/PER] at [ORG] HDFC Bank [/ORG] on [DATE] tomorrow [/DATE]."
        )
        schema = {
            "type": "object",
            "properties": {
                "recipient": {"type": "string", "description": "Person receiving the money transfer"},
                "bank": {"type": "string", "description": "Bank or financial organization"},
                "amount": {"type": "number", "description": "Amount of money to transfer"},
                "transfer_date": {"type": "string", "format": "date", "description": "Date of transfer"},
            },
        }
        res = extractor.extract(tagged, schema, enable_fallback=True)
        self.assertEqual(
            res["transcript"],
            "Please transfer two thousand rupees to Rahul Sharma at HDFC Bank on tomorrow.",
        )
        self.assertEqual(set(res["data"].keys()), {"recipient", "bank", "amount", "transfer_date"})
        self.assertEqual(res["data"]["amount"], 2000.0)
        self.assertEqual(res["data"]["transfer_date"], "tomorrow")
        self.assertEqual(len(res["raw_spans"]), 5)

    @unittest.skipIf(not REAL_POTION_DIR.is_dir(), "tinyasr_work/potion_int8 not exported")
    def test_real_potion_50_schema_tuner_smoke(self) -> None:
        from src.binder.tune_thresholds import tune_thresholds

        embedder = Int8StaticEmbedder(REAL_POTION_DIR)
        report = tune_thresholds(
            embedder,
            threshold_grid=(0.22, 0.28),
            fallback_grid=(0.45, 0.55),
        )
        self.assertEqual(report["num_cases"], 50)
        self.assertGreaterEqual(report["best"]["f1"], 0.80)


if __name__ == "__main__":
    unittest.main()
