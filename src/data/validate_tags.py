"""Strict validator and CLI for the Universal 12-Tag Ontology (LLD 01).

Pure Python stdlib module (no external dependencies required).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from src.common.tags import (
    CLOSE_TAG_SET,
    CLOSE_TO_NAME,
    CLOSING_PUNCT,
    OPEN_TAG_SET,
    OPEN_TO_NAME,
    OPENING_PUNCT,
    TAG_SET,
    TAG_TOKEN_RE,
    strip_tags,
)


@dataclass
class ValidationResult:
    """Result of validating a tagged transcript."""

    valid: bool
    errors: list[str] = field(default_factory=list)
    clean_text: str = ""
    spans: list[tuple[str, str]] = field(default_factory=list)


def _leading_hws(s: str, start: int) -> str:
    """Return horizontal whitespace starting at ``start``."""
    i = start
    n = len(s)
    while i < n and s[i] in (" ", "\t"):
        i += 1
    return s[start:i]


def _trailing_hws(s: str, end: int) -> str:
    """Return horizontal whitespace ending immediately before ``end``."""
    i = end
    while i > 0 and s[i - 1] in (" ", "\t"):
        i -= 1
    return s[i:end]


def _check_open_tag_whitespace(
    text: str, start: int, end: int, token: str, errors: list[str]
) -> None:
    """Validate whitespace rules immediately before and after an opening tag."""
    ws_before = _trailing_hws(text, start)
    before_idx = start - len(ws_before)

    if ws_before:
        if len(ws_before) > 1 or ws_before != " ":
            errors.append(
                f"Invalid whitespace {ws_before!r} before '{token}' at index {start} "
                "(expected a single space)"
            )
    elif before_idx > 0:
        prev_ch = text[before_idx - 1]
        if prev_ch not in "\r\n" and prev_ch not in OPENING_PUNCT:
            errors.append(
                f"Missing space before '{token}' at index {start} "
                f"(preceded by {prev_ch!r})"
            )

    ws_after = _leading_hws(text, end)
    if ws_after and (len(ws_after) > 1 or ws_after != " "):
        errors.append(
            f"Invalid whitespace {ws_after!r} after '{token}' at index {end} "
            "(expected at most a single space)"
        )


def _check_close_tag_whitespace(
    text: str, start: int, end: int, token: str, errors: list[str]
) -> None:
    """Validate whitespace rules immediately before and after a closing tag."""
    ws_before = _trailing_hws(text, start)
    if ws_before and (len(ws_before) > 1 or ws_before != " "):
        errors.append(
            f"Invalid whitespace {ws_before!r} before '{token}' at index {start} "
            "(expected at most a single space)"
        )

    ws_after = _leading_hws(text, end)
    after_idx = end + len(ws_after)

    if ws_after:
        if len(ws_after) > 1 or ws_after != " ":
            errors.append(
                f"Invalid whitespace {ws_after!r} after '{token}' at index {end} "
                "(expected a single space)"
            )
    elif after_idx < len(text):
        next_ch = text[after_idx]
        if next_ch not in "\r\n" and next_ch not in CLOSING_PUNCT:
            errors.append(
                f"Missing space after '{token}' at index {end} "
                f"(followed by {next_ch!r})"
            )


def validate_tagged_text(text: str, check_whitespace: bool = True) -> ValidationResult:
    """Validate ``text`` against the Universal 12-Tag Ontology rules.

    Checks:
    - Non-empty, non-whitespace-only string.
    - No unknown bracketed tags matching ``\\[/?.+?\\]`` identifier syntax
      (including wrong case like ``[per]``).
    - No nested tags.
    - No unclosed, orphan closing, or mismatched tags.
    - No empty or whitespace-only entity spans.
    - Optionally (when ``check_whitespace=True``), enforces LLD 01 whitespace
      boundaries around opening and closing tags.
    """
    if not isinstance(text, str):
        return ValidationResult(
            valid=False,
            errors=[f"Expected string text, got {type(text).__name__}"],
            clean_text="",
            spans=[],
        )

    if not text.strip():
        return ValidationResult(
            valid=False,
            errors=["Text is empty or whitespace-only"],
            clean_text=text,
            spans=[],
        )

    errors: list[str] = []
    spans: list[tuple[str, str]] = []
    # Stack entries: (tag_name, open_start, open_end, is_nested)
    stack: list[tuple[str, int, int, bool]] = []

    for match in TAG_TOKEN_RE.finditer(text):
        token = match.group(0)
        start, end = match.start(), match.end()

        if token not in TAG_SET:
            errors.append(f"Unknown or invalid tag '{token}' at index {start}")
            continue

        if token in OPEN_TAG_SET:
            name = OPEN_TO_NAME[token]
            is_nested = len(stack) > 0
            if is_nested:
                outer_name = stack[-1][0]
                errors.append(
                    f"Nested tag '{token}' inside '[{outer_name}]' at index {start}"
                )
            if check_whitespace:
                _check_open_tag_whitespace(text, start, end, token, errors)
            stack.append((name, start, end, is_nested))
        elif token in CLOSE_TAG_SET:
            name = CLOSE_TO_NAME[token]
            if check_whitespace:
                _check_close_tag_whitespace(text, start, end, token, errors)
            if not stack:
                errors.append(f"Orphan closing tag '{token}' at index {start}")
                continue
            open_name, open_start, open_end, is_nested = stack.pop()
            if open_name != name:
                errors.append(
                    f"Mismatched closing tag '{token}' at index {start} "
                    f"(expected '[/{open_name}]' for '[{open_name}]' opened at index {open_start})"
                )
                continue
            span_raw = text[open_end:start]
            span_stripped = span_raw.strip()
            if not span_stripped:
                errors.append(
                    f"Empty or whitespace-only span for tag '[{open_name}]' "
                    f"at index {open_start}"
                )
            elif not is_nested:
                spans.append((open_name, span_stripped))

    for open_name, open_start, _, _ in stack:
        errors.append(f"Unclosed tag '[{open_name}]' opened at index {open_start}")

    clean_text = strip_tags(text)
    return ValidationResult(
        valid=len(errors) == 0,
        errors=errors,
        clean_text=clean_text,
        spans=spans,
    )


def validate_roundtrip(
    tagged_text: str,
    original_clean_text: str,
    check_whitespace: bool = True,
) -> ValidationResult:
    """Validate tagged text and verify exact character-for-character roundtrip."""
    result = validate_tagged_text(tagged_text, check_whitespace=check_whitespace)
    if not isinstance(original_clean_text, str):
        result.errors.append(
            f"Expected string original_clean_text, got {type(original_clean_text).__name__}"
        )
        result.valid = False
        return result

    if result.clean_text != original_clean_text:
        result.errors.append(
            "Roundtrip mismatch: stripped text "
            f"{result.clean_text!r} != expected {original_clean_text!r}"
        )
        result.valid = False
    return result


def validate_jsonl(
    input_path: Path,
    clean_key: str = "clean_text",
    text_key: str = "text",
    check_whitespace: bool = True,
    strict: bool = False,
) -> tuple[dict[str, object], int]:
    """Validate all records in a JSONL file and return ``(summary, exit_code)``."""
    total = 0
    valid_count = 0
    invalid_count = 0
    roundtrip_checked = 0
    tag_counts: Counter[str] = Counter()
    error_samples: list[dict[str, object]] = []
    max_samples = 20

    with input_path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            total += 1

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                invalid_count += 1
                if len(error_samples) < max_samples:
                    error_samples.append(
                        {"line": line_no, "errors": [f"Invalid JSON: {exc}"]}
                    )
                continue

            if not isinstance(record, dict):
                invalid_count += 1
                if len(error_samples) < max_samples:
                    error_samples.append(
                        {
                            "line": line_no,
                            "errors": [
                                f"Expected JSON object, got {type(record).__name__}"
                            ],
                        }
                    )
                continue

            if text_key not in record:
                invalid_count += 1
                if len(error_samples) < max_samples:
                    error_samples.append(
                        {
                            "line": line_no,
                            "errors": [f"Missing required text key '{text_key}'"],
                        }
                    )
                continue

            tagged_text = record[text_key]
            has_clean = clean_key in record and record[clean_key] is not None

            if has_clean:
                roundtrip_checked += 1
                res = validate_roundtrip(
                    tagged_text,
                    record[clean_key],
                    check_whitespace=check_whitespace,
                )
            elif strict:
                res = validate_tagged_text(
                    tagged_text, check_whitespace=check_whitespace
                )
                res.errors.append(
                    f"Missing required clean key '{clean_key}' in strict mode"
                )
                res.valid = False
            else:
                res = validate_tagged_text(
                    tagged_text, check_whitespace=check_whitespace
                )

            if res.valid:
                valid_count += 1
                for tag_name, _ in res.spans:
                    tag_counts[tag_name] += 1
            else:
                invalid_count += 1
                if len(error_samples) < max_samples:
                    error_samples.append(
                        {
                            "line": line_no,
                            "text": tagged_text,
                            "errors": res.errors,
                        }
                    )

    summary: dict[str, object] = {
        "file": str(input_path),
        "total": total,
        "valid": valid_count,
        "invalid": invalid_count,
        "roundtrip_checked": roundtrip_checked,
        "tag_counts": dict(sorted(tag_counts.items())),
        "error_samples": error_samples,
    }
    return summary, (1 if invalid_count > 0 else 0)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m src.data.validate_tags",
        description="Validate tagged JSONL records against the Universal 12-Tag Ontology.",
    )
    parser.add_argument("input", help="Path to input JSONL file.")
    parser.add_argument(
        "--clean-key",
        default="clean_text",
        help="JSON key containing original untagged text for roundtrip checks (default: clean_text).",
    )
    parser.add_argument(
        "--text-key",
        default="text",
        help="JSON key containing tagged text (default: text).",
    )
    parser.add_argument(
        "--no-whitespace-check",
        action="store_true",
        help="Disable LLD 01 whitespace boundary checks around tags.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Require --clean-key on every record for exact roundtrip validation.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    input_path = Path(args.input)
    if not input_path.is_file():
        print(
            json.dumps({"error": f"File not found: {input_path}"}, indent=2),
            file=sys.stderr,
        )
        return 1

    summary, exit_code = validate_jsonl(
        input_path=input_path,
        clean_key=args.clean_key,
        text_key=args.text_key,
        check_whitespace=not args.no_whitespace_check,
        strict=args.strict,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
