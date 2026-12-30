"""Offline teacher-LLM tagging pipeline for real speech corpora (LLD 01).

Pure Python stdlib module providing:
- ``RuleBasedAnchorTagger``: deterministic offline baseline using priority-ordered
  regex/gazetteer span matchers guaranteeing exact clean-text roundtrip.
- ``OpenAICompatibleLLMTagger``: optional HTTP teacher-LLM adapter configured via
  ``LLM_API_KEY``, ``LLM_BASE_URL``, and ``LLM_MODEL`` environment variables.

Every tagged transcript is strictly verified with ``validate_roundtrip``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from src.common.tags import CLOSING_PUNCT, OPENING_PUNCT, UNIVERSAL_TAG_NAMES
from src.data.validate_tags import validate_roundtrip

# ---------------------------------------------------------------------------
# Rule-based anchor patterns (ordered highest priority first)
# ---------------------------------------------------------------------------

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

_PHONE_RE = re.compile(
    r"(?:\+\d{1,3}[\s-]?)?"
    r"(?:\(\d{2,4}\)[\s-]?)?"
    r"(?:\d{5}[\s-]\d{5}|\d{3}[\s-]\d{3}[\s-]\d{4}|\d{10})\b"
)

_MONEY_RE = re.compile(
    r"(?:"
    r"(?:Rs\.?|INR|USD|EUR|GBP|[$€£₹])\s*\d+(?:,\d{2,3})*(?:\.\d+)?"
    r"(?:\s+(?:lakh|crore|thousand|million|billion)(?:\s+rupees)?)?"
    r"|"
    r"\d+(?:,\d{2,3})*(?:\.\d+)?\s+"
    r"(?:(?:lakh|crore|thousand|million|billion)\s+)?"
    r"(?:rupees|rupee|INR|dollars|dollar|euros|euro|pounds|pound|bucks)"
    r")",
    re.IGNORECASE,
)

_TIME_RE = re.compile(
    r"\b(?:"
    r"(?:1[0-2]|0?[1-9])(?::[0-5]\d)?\s*(?:a\.?m\.?|p\.?m\.?)"
    r"|(?:[01]?\d|2[0-3]):[0-5]\d"
    r"|(?:1[0-2]|[1-9])\s+o'clock"
    r"|noon|midnight"
    r")\b",
    re.IGNORECASE,
)

_MONTHS = (
    "January|February|March|April|May|June|July|August|September|October|November|December"
    "|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec"
)
_WEEKDAYS = "Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday"

_DATE_RE = re.compile(
    rf"\b(?:"
    rf"\d{{4}}-\d{{2}}-\d{{2}}"
    rf"|\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{_MONTHS})(?:\s+\d{{4}})?"
    rf"|(?:{_MONTHS})\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?"
    rf"|(?:next|this|last|every)\s+(?:{_WEEKDAYS}|week|month|year)"
    rf"|today|tomorrow|yesterday"
    rf"|{_WEEKDAYS}"
    rf")\b",
    re.IGNORECASE,
)

_ORG_GAZETTEER: tuple[str, ...] = (
    "State Bank of India",
    "Kotak Mahindra Bank",
    "Apollo Clinic",
    "City Hospital",
    "Fortis Healthcare",
    "Max Hospital",
    "Reliance Digital",
    "HDFC Bank",
    "ICICI Bank",
    "Axis Bank",
    "Chase Bank",
    "Air India",
    "IndiGo",
    "Vistara",
    "Swiggy",
    "Zomato",
    "Tata 1mg",
    "Acme Corp",
    "Amazon",
    "Flipkart",
    "Google Calendar",
    "Delta Air Lines",
    "Singapore Airlines",
)

_LOC_GAZETTEER: tuple[str, ...] = (
    "San Francisco",
    "New York",
    "Connaught Place",
    "Bandra West",
    "Andheri East",
    "Salt Lake",
    "Hitec City",
    "Mumbai",
    "Bengaluru",
    "Bangalore",
    "Delhi",
    "Hyderabad",
    "Pune",
    "Chennai",
    "Kolkata",
    "Jaipur",
    "Ahmedabad",
    "Kochi",
    "Indiranagar",
    "Koramangala",
    "Whitefield",
    "London",
    "Singapore",
    "Toronto",
    "Dubai",
    "Tokyo",
    "Sydney",
    "Berlin",
    "Paris",
)

_ACTION_VERBS: tuple[str, ...] = (
    "reschedule",
    "schedule",
    "transfer",
    "download",
    "activate",
    "escalate",
    "deliver",
    "confirm",
    "replace",
    "approve",
    "cancel",
    "remind",
    "refund",
    "verify",
    "update",
    "submit",
    "return",
    "order",
    "renew",
    "track",
    "email",
    "book",
    "send",
    "call",
    "pay",
)

_ORG_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(x) for x in _ORG_GAZETTEER) + r")\b",
    re.IGNORECASE,
)
_LOC_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(x) for x in _LOC_GAZETTEER) + r")\b",
    re.IGNORECASE,
)
_ACTION_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(x) for x in _ACTION_VERBS) + r")\b",
    re.IGNORECASE,
)
_NUM_RE = re.compile(r"\b\d+(?:,\d{3})*(?:\.\d+)?\b")

_RULE_PIPELINE: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("EMAIL", _EMAIL_RE),
    ("PHONE", _PHONE_RE),
    ("MONEY", _MONEY_RE),
    ("TIME", _TIME_RE),
    ("DATE", _DATE_RE),
    ("ORG", _ORG_RE),
    ("LOC", _LOC_RE),
    ("ACTION", _ACTION_RE),
    ("NUM", _NUM_RE),
)


def _has_clean_tag_boundaries(text: str, start: int, end: int) -> bool:
    """Return True if wrapping ``text[start:end]`` preserves LLD 01 whitespace rules."""
    if start > 0:
        prev_ch = text[start - 1]
        if prev_ch in (" ", "\t"):
            # Avoid introducing a double-space boundary error before [TAG].
            if start >= 2 and text[start - 2] in (" ", "\t"):
                return False
            if prev_ch == "\t":
                return False
        elif prev_ch not in "\r\n" and prev_ch not in OPENING_PUNCT:
            return False

    if end < len(text):
        next_ch = text[end]
        if next_ch in (" ", "\t"):
            if end + 1 < len(text) and text[end + 1] in (" ", "\t"):
                return False
            if next_ch == "\t":
                return False
        elif next_ch not in "\r\n" and next_ch not in CLOSING_PUNCT:
            return False

    return True


class TranscriptTagger(ABC):
    """Abstract pluggable teacher backend for tagging real speech transcripts."""

    @abstractmethod
    def tag_text(self, clean_text: str) -> str:
        """Return ``clean_text`` annotated inline with universal tags."""


class RuleBasedAnchorTagger(TranscriptTagger):
    """Deterministic offline regex/gazetteer tagger preserving exact clean text."""

    def tag_text(self, clean_text: str) -> str:
        if not clean_text or not clean_text.strip():
            return clean_text

        chosen: list[tuple[int, int, str]] = []

        def overlaps_existing(s: int, e: int) -> bool:
            for cs, ce, _ in chosen:
                # Require at least 1 character gap so tags never collide directly.
                if s <= ce and e >= cs:
                    return True
            return False

        for tag_name, pattern in _RULE_PIPELINE:
            for match in pattern.finditer(clean_text):
                start, end = match.start(), match.end()
                if not clean_text[start:end].strip():
                    continue
                if overlaps_existing(start, end):
                    continue
                if not _has_clean_tag_boundaries(clean_text, start, end):
                    continue
                chosen.append((start, end, tag_name))

        if not chosen:
            return clean_text

        chosen.sort(key=lambda item: item[0])
        out: list[str] = []
        cursor = 0
        for start, end, tag_name in chosen:
            out.append(clean_text[cursor:start])
            out.append(f"[{tag_name}] {clean_text[start:end]} [/{tag_name}]")
            cursor = end
        out.append(clean_text[cursor:])
        return "".join(out)


class OpenAICompatibleLLMTagger(TranscriptTagger):
    """Optional OpenAI-compatible HTTP teacher-LLM tagger."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: int = 30,
        opener: Callable[..., Any] | None = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.environ.get("LLM_API_KEY", "")
        self.base_url = (
            base_url
            if base_url is not None
            else os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self.model = (
            model if model is not None else os.environ.get("LLM_MODEL", "gpt-4o-mini")
        )
        self.timeout = timeout
        self._opener = opener or urllib.request.urlopen

    def tag_text(self, clean_text: str) -> str:
        if not self.api_key:
            raise RuntimeError(
                "LLM_API_KEY environment variable is required for OpenAICompatibleLLMTagger"
            )
        tag_list = ", ".join(UNIVERSAL_TAG_NAMES)
        system_prompt = (
            "You are a strict inline entity tagger. Copy the input transcript EXACTLY "
            "character-for-character and insert ONLY inline tags from this 12-tag ontology: "
            f"{tag_list}. Use format `[TAG] span [/TAG]` with single spaces outside tags "
            "except before closing punctuation. Do NOT rewrite, normalize, drop, or add "
            "any characters, words, or punctuation. Never nest tags. Return ONLY the tagged text."
        )
        payload = json.dumps(
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": clean_text},
                ],
                "temperature": 0.0,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url=f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with self._opener(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"LLM tagging request failed: {exc}") from exc

        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Unexpected LLM response schema: {exc}") from exc
        return str(content).strip()


def tag_real_speech_jsonl(
    input_path: Path,
    output_path: Path,
    tagger: TranscriptTagger,
    limit: int | None = None,
    check_whitespace: bool = True,
) -> dict[str, object]:
    """Tag records from ``input_path`` and write roundtrip-verified records to ``output_path``."""
    total = 0
    accepted = 0
    rejected = 0
    tag_counts: Counter[str] = Counter()
    rejection_reasons: Counter[str] = Counter()
    rejected_samples: list[dict[str, object]] = []
    max_samples = 20

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with (
        input_path.open("r", encoding="utf-8") as fin,
        output_path.open("w", encoding="utf-8") as fout,
    ):
        for line_no, raw_line in enumerate(fin, start=1):
            line = raw_line.strip()
            if not line:
                continue
            if limit is not None and total >= limit:
                break
            total += 1

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                rejected += 1
                reason = f"Invalid JSON: {exc}"
                rejection_reasons["Invalid JSON"] += 1
                if len(rejected_samples) < max_samples:
                    rejected_samples.append({"line": line_no, "errors": [reason]})
                continue

            if not isinstance(record, dict):
                rejected += 1
                rejection_reasons["Expected JSON object"] += 1
                if len(rejected_samples) < max_samples:
                    rejected_samples.append(
                        {"line": line_no, "errors": ["Expected JSON object"]}
                    )
                continue

            rec_id = str(record.get("id", f"utt_{line_no:06d}"))
            original_clean = record.get("clean_text")
            if original_clean is None:
                original_clean = record.get("text")

            if not isinstance(original_clean, str) or not original_clean.strip():
                rejected += 1
                reason = "Missing or empty transcript ('clean_text' or 'text')"
                rejection_reasons[reason] += 1
                if len(rejected_samples) < max_samples:
                    rejected_samples.append({"id": rec_id, "line": line_no, "errors": [reason]})
                continue

            try:
                tagged_text = tagger.tag_text(original_clean)
            except RuntimeError as exc:
                rejected += 1
                rejection_reasons["Tagger error"] += 1
                if len(rejected_samples) < max_samples:
                    rejected_samples.append(
                        {"id": rec_id, "line": line_no, "errors": [str(exc)]}
                    )
                continue

            res = validate_roundtrip(
                tagged_text,
                original_clean,
                check_whitespace=check_whitespace,
            )
            if not res.valid:
                rejected += 1
                for err in res.errors:
                    key = err.split(":", 1)[0] if err.startswith("Roundtrip mismatch") else err.split(" at index ")[0]
                    rejection_reasons[key] += 1
                if len(rejected_samples) < max_samples:
                    rejected_samples.append(
                        {
                            "id": rec_id,
                            "line": line_no,
                            "clean_text": original_clean,
                            "tagged_text": tagged_text,
                            "errors": res.errors,
                        }
                    )
                continue

            accepted += 1
            for tag_name, _ in res.spans:
                tag_counts[tag_name] += 1

            out_record: dict[str, object] = {"id": rec_id}
            if "audio_path" in record:
                out_record["audio_path"] = record["audio_path"]
            elif "recording" in record:
                out_record["recording"] = record["recording"]
            out_record["text"] = tagged_text
            out_record["clean_text"] = original_clean
            out_record["spans"] = [[t, s] for t, s in res.spans]
            for extra_key in ("duration", "lang", "speaker", "split"):
                if extra_key in record:
                    out_record[extra_key] = record[extra_key]

            fout.write(json.dumps(out_record, ensure_ascii=False) + "\n")

    return {
        "input": str(input_path),
        "output": str(output_path),
        "total": total,
        "accepted": accepted,
        "rejected": rejected,
        "tag_counts": dict(sorted(tag_counts.items())),
        "rejection_reasons": dict(sorted(rejection_reasons.items())),
        "rejected_samples": rejected_samples,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m src.data.tag_real_speech",
        description="Tag real speech transcripts with roundtrip verification (LLD 01).",
    )
    parser.add_argument("--input", required=True, help="Input JSONL file.")
    parser.add_argument("--output", required=True, help="Output JSONL file.")
    parser.add_argument(
        "--backend",
        choices=("rule", "llm"),
        default="rule",
        help="Tagging backend (default: rule).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of input records to process.",
    )
    parser.add_argument(
        "--no-whitespace-check",
        action="store_true",
        help="Disable LLD 01 whitespace boundary checks during validation.",
    )
    parser.add_argument(
        "--summary-out",
        default=None,
        help="Optional path to write summary JSON.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    input_path = Path(args.input)
    if not input_path.is_file():
        print(
            json.dumps({"error": f"Input file not found: {input_path}"}, indent=2),
            file=sys.stderr,
        )
        return 1

    if args.backend == "rule":
        tagger: TranscriptTagger = RuleBasedAnchorTagger()
    else:
        tagger = OpenAICompatibleLLMTagger()

    summary = tag_real_speech_jsonl(
        input_path=input_path,
        output_path=Path(args.output),
        tagger=tagger,
        limit=args.limit,
        check_whitespace=not args.no_whitespace_check,
    )

    if args.summary_out:
        summary_path = Path(args.summary_out)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
