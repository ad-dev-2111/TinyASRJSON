"""Deterministic type coercion and spoken-number parsing for LLD 03."""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from src.binder.embedder import Int8StaticEmbedder
    from src.binder.schema_flatten import SchemaField

_UNITS: dict[str, int] = {
    "zero": 0,
    "oh": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}

_TENS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fourty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_LARGE_SCALES: dict[str, int] = {
    "thousand": 1_000,
    "thousands": 1_000,
    "lakh": 100_000,
    "lakhs": 100_000,
    "lac": 100_000,
    "lacs": 100_000,
    "million": 1_000_000,
    "millions": 1_000_000,
    "crore": 10_000_000,
    "crores": 10_000_000,
    "billion": 1_000_000_000,
    "billions": 1_000_000_000,
}

_IGNORED_WORDS: frozenset[str] = frozenset(
    {
        "and",
        "a",
        "an",
        "rupee",
        "rupees",
        "rs",
        "inr",
        "paise",
        "dollar",
        "dollars",
        "usd",
        "cent",
        "cents",
        "euro",
        "euros",
        "eur",
        "pound",
        "pounds",
        "gbp",
        "bucks",
        "only",
        "approx",
        "approximately",
        "about",
        "around",
        "roughly",
        "nearly",
        "total",
        "per",
        "each",
    }
)

_NEGATIVE_WORDS: frozenset[str] = frozenset({"minus", "negative"})
_POSITIVE_WORDS: frozenset[str] = frozenset({"plus", "positive"})

_AFFIRMATIVE_TOKENS: frozenset[str] = frozenset(
    {
        "yes",
        "true",
        "confirm",
        "confirmed",
        "enable",
        "enabled",
        "agree",
        "book",
        "ok",
        "okay",
        "on",
    }
)
_NEGATIVE_TOKENS: frozenset[str] = frozenset(
    {
        "no",
        "false",
        "cancel",
        "cancelled",
        "canceled",
        "disable",
        "disabled",
        "deny",
        "off",
        "none",
    }
)

_CURRENCY_SYMBOLS_RE = re.compile(r"[₹$€£¥]")
_NUMBER_COMMA_RE = re.compile(r"(?<=\d),(?=\d)")
_NUMERIC_TOKEN_RE = re.compile(r"^([+-]?\d+(?:\.\d+)?)([kmb])?$")
_WORD_CLEAN_RE = re.compile(r"[^a-z0-9.+\-\s]")
_SUFFIX_MULT = {"k": 1_000.0, "m": 1_000_000.0, "b": 1_000_000_000.0}


def _to_int_or_float(value: float) -> int | float:
    if not math.isfinite(value):
        return value
    rounded = round(value)
    if math.isclose(value, rounded, rel_tol=0.0, abs_tol=1e-9):
        return int(rounded)
    return float(value)


def _normalize_primary_type(field_type: str | None) -> str:
    if not field_type:
        return "string"
    return field_type.strip().lower()


def parse_spoken_number(text: str) -> int | float | None:
    """Parse digits, currency strings, English words, and Indian lakh/crore units.

    Examples:
        - ``"2,500"`` -> ``2500``
        - ``"$50.75"`` -> ``50.75``
        - ``"₹1,50,000"`` -> ``150000``
        - ``"two thousand rupees"`` -> ``2000``
        - ``"one lakh fifty thousand"`` -> ``150000``
        - ``"3.5 crore"`` -> ``35000000``
        - ``"minus forty-two"`` -> ``-42``
    """
    if not isinstance(text, str):
        return None
    raw = text.strip()
    if not raw:
        return None

    # Remove currency symbols and commas embedded in digits (supports Indian 1,50,000).
    cleaned = _CURRENCY_SYMBOLS_RE.sub(" ", raw.lower())
    cleaned = _NUMBER_COMMA_RE.sub("", cleaned)
    cleaned = cleaned.replace("—", " ").replace("–", " ")
    # Replace hyphens between word characters (e.g. "forty-two") while keeping leading -42.
    cleaned = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", cleaned)
    cleaned = _WORD_CLEAN_RE.sub(" ", cleaned)
    # Strip trailing sentence periods from tokens without disturbing decimals like 3.5.
    raw_tokens = [tok.strip(".") for tok in cleaned.split() if tok.strip(".")]
    if not raw_tokens:
        return None

    sign = 1.0
    total = 0.0
    current = 0.0
    seen_number = False
    in_decimal = False
    decimal_scale = 0.1
    has_sign_prefix = False

    i = 0
    while i < len(raw_tokens):
        tok = raw_tokens[i]

        if tok in _NEGATIVE_WORDS and not seen_number:
            sign = -1.0
            has_sign_prefix = True
            i += 1
            continue
        if tok in _POSITIVE_WORDS and not seen_number:
            sign = 1.0
            has_sign_prefix = True
            i += 1
            continue
        if tok in _IGNORED_WORDS:
            if in_decimal:
                in_decimal = False
            i += 1
            continue
        if tok in ("point", "dot"):
            if seen_number or i + 1 < len(raw_tokens):
                in_decimal = True
                decimal_scale = 0.1
                i += 1
                continue
            return None

        # Literal numeric token such as "2500", "50.75", "-42", "3.5", "12k".
        m = _NUMERIC_TOKEN_RE.match(tok)
        if m:
            num_str, suffix = m.group(1), m.group(2)
            val = float(num_str)
            if not seen_number and val < 0 and not has_sign_prefix:
                sign = -1.0
                val = abs(val)
            if suffix:
                val *= _SUFFIX_MULT[suffix]
            if in_decimal:
                # e.g. "two point 5" -> 2.5
                frac = val
                while frac >= 1.0:
                    frac /= 10.0
                current += frac
                in_decimal = False
            else:
                current += val
            seen_number = True
            i += 1
            continue

        if tok in _UNITS:
            val = float(_UNITS[tok])
            if in_decimal:
                current += val * decimal_scale
                decimal_scale *= 0.1
            else:
                current += val
            seen_number = True
            i += 1
            continue

        if tok in _TENS:
            val = float(_TENS[tok])
            if in_decimal:
                in_decimal = False
            current += val
            seen_number = True
            i += 1
            continue

        if tok == "hundred" or tok == "hundreds":
            in_decimal = False
            if current == 0.0:
                current = 100.0
            else:
                current *= 100.0
            seen_number = True
            i += 1
            continue

        if tok in _LARGE_SCALES:
            in_decimal = False
            scale = float(_LARGE_SCALES[tok])
            if current == 0.0 and not seen_number:
                total += scale
            elif current == 0.0:
                # Handle e.g. "one hundred thousand" (already in current) vs repeated scale.
                total = (total if total != 0.0 else 1.0) * scale
            else:
                total += current * scale
                current = 0.0
            seen_number = True
            i += 1
            continue

        # Unknown word: reject if we have no numeric context or if it is not a trailing filler.
        return None

    if not seen_number:
        return None
    return _to_int_or_float(sign * (total + current))


def _coerce_boolean(raw_text: str) -> bool | None:
    norm = re.sub(r"[^a-z\s]", " ", raw_text.lower())
    tokens = norm.split()
    if not tokens:
        return None

    has_pos = any(tok in _AFFIRMATIVE_TOKENS for tok in tokens)
    has_neg = any(tok in _NEGATIVE_TOKENS for tok in tokens)
    if has_pos and not has_neg:
        return True
    if has_neg and not has_pos:
        return False
    return None


def _coerce_enum(
    raw_text: str,
    enum_values: list[Any],
    embedder: Int8StaticEmbedder | None = None,
) -> Any:
    if not enum_values:
        return None
    stripped = raw_text.strip()
    if not stripped:
        return None

    lowered = stripped.lower()
    # Exact case-insensitive match fast path.
    for val in enum_values:
        if str(val).strip().lower() == lowered:
            return val

    if embedder is not None:
        labels = [stripped] + [str(val) for val in enum_values]
        vecs = embedder.encode(labels)
        query = vecs[0]
        candidates = vecs[1:]
        sims = candidates @ query
        best_idx = int(np.argmax(sims))
        return enum_values[best_idx]

    # Deterministic fallback without embedder: substring match only.
    for val in enum_values:
        cand = str(val).strip().lower()
        if cand and (cand in lowered or lowered in cand):
            return val
    return None


def coerce_value(
    raw_text: str,
    field: SchemaField,
    embedder: Int8StaticEmbedder | None = None,
) -> Any:
    """Coerce an extracted span string into the target JSON Schema field type."""
    if not isinstance(raw_text, str):
        return None
    stripped = raw_text.strip()
    if not stripped:
        return None

    field_type = _normalize_primary_type(field.type)

    if field_type == "array":
        item_type = field.items_type or "string"
        if field.items_enum:
            return _coerce_enum(stripped, field.items_enum, embedder=embedder)
        if item_type == "integer":
            num = parse_spoken_number(stripped)
            return round(num) if num is not None else None
        if item_type == "number":
            num = parse_spoken_number(stripped)
            return float(num) if num is not None else None
        if item_type == "boolean":
            return _coerce_boolean(stripped)
        return stripped

    if field.enum:
        return _coerce_enum(stripped, field.enum, embedder=embedder)

    if field_type == "integer":
        num = parse_spoken_number(stripped)
        return round(num) if num is not None else None

    if field_type == "number":
        num = parse_spoken_number(stripped)
        return float(num) if num is not None else None

    if field_type == "boolean":
        return _coerce_boolean(stripped)

    return stripped
