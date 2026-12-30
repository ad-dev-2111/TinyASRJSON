"""Universal 12-Tag Ontology and tag text helpers (LLD 01).

Pure Python stdlib module so data validation and tooling can run anywhere
without ML dependencies.
"""

from __future__ import annotations

import re

UNIVERSAL_TAG_NAMES: list[str] = [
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
]

UNIVERSAL_TAGS: list[str] = [
    tag
    for name in UNIVERSAL_TAG_NAMES
    for tag in (f"[{name}]", f"[/{name}]")
]

TAG_SET: frozenset[str] = frozenset(UNIVERSAL_TAGS)
OPEN_TAG_SET: frozenset[str] = frozenset(f"[{name}]" for name in UNIVERSAL_TAG_NAMES)
CLOSE_TAG_SET: frozenset[str] = frozenset(f"[/{name}]" for name in UNIVERSAL_TAG_NAMES)
OPEN_TO_NAME: dict[str, str] = {f"[{name}]": name for name in UNIVERSAL_TAG_NAMES}
CLOSE_TO_NAME: dict[str, str] = {f"[/{name}]": name for name in UNIVERSAL_TAG_NAMES}

# Matches candidate bracketed tag tokens such as [PER], [/PER], [per], [UNKNOWN_1].
TAG_TOKEN_RE: re.Pattern[str] = re.compile(r"\[/?[A-Za-z_][A-Za-z0-9_]*\]")

# Matches strictly the 24 valid universal open/close tag tokens.
_UNIVERSAL_TAG_RE: re.Pattern[str] = re.compile(
    "(" + "|".join(re.escape(tag) for tag in UNIVERSAL_TAGS) + ")"
)

OPENING_PUNCT: frozenset[str] = frozenset("([{\"'“‘")
CLOSING_PUNCT: frozenset[str] = frozenset(".,!?;:)]}\"'”’")
UNAMBIGUOUS_OPENING_PUNCT: frozenset[str] = frozenset("([{“‘")
UNAMBIGUOUS_CLOSING_PUNCT: frozenset[str] = frozenset(".,!?;:)]}”’")


def strip_tags(text: str) -> str:
    """Remove all UNIVERSAL_TAGS cleanly while preserving original spacing.

    Extra horizontal whitespace introduced by tag removal is collapsed to at
    most a single space without altering punctuation spacing that was present
    outside the tags. Unknown bracketed tokens are left untouched.
    """
    if not text:
        return ""

    parts = _UNIVERSAL_TAG_RE.split(text)
    if len(parts) == 1:
        return text

    out: list[str] = []
    in_tag_run = False
    ws_before_run = False
    ws_mid_run = False
    ws_after_run = False
    last_non_ws_left = ""

    last_idx = len(parts) - 1
    for i in range(0, len(parts), 2):
        seg = parts[i]
        is_last = i == last_idx

        if not in_tag_run:
            if is_last:
                out.append(seg)
            else:
                body = seg.rstrip(" \t")
                ws_before_run = len(body) < len(seg)
                ws_mid_run = False
                ws_after_run = False
                if body:
                    out.append(body)
                    last_non_ws_left = body[-1]
                in_tag_run = True
        else:
            stripped_l = seg.lstrip(" \t")
            had_ws_l = len(stripped_l) < len(seg)

            if stripped_l == "" and not is_last:
                # Only horizontal whitespace between consecutive universal tags.
                if had_ws_l:
                    ws_mid_run = True
                continue

            ws_after_run = had_ws_l

            if is_last:
                body = stripped_l
                next_ws_before = False
            else:
                body = stripped_l.rstrip(" \t")
                next_ws_before = len(body) < len(stripped_l)

            if body:
                if last_non_ws_left:
                    right_char = body[0]
                    no_space_before_right = (
                        right_char in "\r\n" and not ws_after_run
                    ) or (
                        right_char in CLOSING_PUNCT and not ws_after_run
                    )
                    no_space_after_left = (
                        last_non_ws_left in "\r\n" and not ws_before_run
                    ) or (
                        last_non_ws_left in OPENING_PUNCT and not ws_before_run
                    )
                    if (
                        (ws_before_run or ws_mid_run or ws_after_run)
                        and not no_space_before_right
                        and not no_space_after_left
                    ):
                        out.append(" ")
                out.append(body)
                last_non_ws_left = body[-1]

            if is_last:
                in_tag_run = False
            else:
                ws_before_run = next_ws_before
                ws_mid_run = False
                ws_after_run = False

    return "".join(out)


def normalize_tag_whitespace(text: str) -> str:
    """Normalize horizontal whitespace around UNIVERSAL_TAGS per LLD 01.

    Rules:
    - Single space before [TAG] unless at start-of-string, after a newline, or
      preceded by opening punctuation (such as ``(`` or ``"``). For ambiguous
      quotes (``"``/``'``), an existing space is preserved so closing quotes
      before a tag are not glued to it.
    - Single space after [/TAG] unless at end-of-string, before a newline, or
      followed by closing punctuation (such as ``.,!?;:)`` or ``"``). For
      ambiguous quotes, an existing space is preserved.
    - Inside tag boundaries, runs of 2+ horizontal spaces are collapsed to a
      single space while preserving single-space or tight boundaries.
    """
    if not text:
        return ""

    parts = _UNIVERSAL_TAG_RE.split(text)
    if len(parts) == 1:
        return text

    out: list[str] = []
    num_tags = (len(parts) - 1) // 2

    for t in range(num_tags):
        seg = parts[2 * t]
        tag = parts[2 * t + 1]
        is_open = tag in OPEN_TAG_SET
        prev_tag = parts[2 * t - 1] if t > 0 else None

        # Separate leading ws (if right after a previous tag) and trailing ws (before `tag`).
        if prev_tag is not None:
            left_body = seg.lstrip(" \t")
            ws_after_prev = seg[: len(seg) - len(left_body)]
        else:
            left_body = seg
            ws_after_prev = ""

        if prev_tag is not None and left_body == "":
            # Gap strictly between `prev_tag` and `tag`.
            if prev_tag in OPEN_TAG_SET and is_open:
                out.append(" " if ws_after_prev else "")
            elif prev_tag in CLOSE_TAG_SET and is_open:
                out.append(" ")
            elif prev_tag in OPEN_TAG_SET and not is_open:
                # Empty span: collapse 2+ spaces to a single space.
                out.append(" " if ws_after_prev else "")
            else:
                out.append(" " if ws_after_prev else "")
        else:
            if prev_tag is not None:
                prev_is_open = prev_tag in OPEN_TAG_SET
                if prev_is_open:
                    # Inside open tag boundary: allow tight or single space.
                    out.append(" " if ws_after_prev else "")
                else:
                    # After close tag boundary before text content.
                    first_ch = left_body[0]
                    if first_ch in "\r\n" or first_ch in UNAMBIGUOUS_CLOSING_PUNCT or first_ch in CLOSING_PUNCT and not ws_after_prev:
                        out.append("")
                    else:
                        out.append(" ")

            # Now emit `left_body` up to its trailing horizontal whitespace before `tag`.
            core = left_body.rstrip(" \t")
            ws_before_tag = left_body[len(core) :]
            out.append(core)

            if is_open:
                if core:
                    last_ch = core[-1]
                    if last_ch in "\r\n" or last_ch in UNAMBIGUOUS_OPENING_PUNCT or last_ch in OPENING_PUNCT and not ws_before_tag:
                        out.append("")
                    else:
                        out.append(" ")
                elif prev_tag is None:
                    # Start of string: strip any leading horizontal whitespace before [TAG].
                    out.append("")
            else:
                # Inside close tag boundary: allow tight or single space.
                out.append(" " if ws_before_tag else "")

        out.append(tag)

    # Trailing segment after the last tag.
    tail = parts[-1]
    last_tag = parts[-2]
    stripped_tail = tail.lstrip(" \t")
    ws_after_last = tail[: len(tail) - len(stripped_tail)]

    if last_tag in OPEN_TAG_SET:
        # Unclosed open tag at tail: preserve tight or single space.
        if stripped_tail:
            out.append(" " if ws_after_last else "")
            out.append(stripped_tail)
    else:
        if stripped_tail:
            first_ch = stripped_tail[0]
            if first_ch in "\r\n" or first_ch in UNAMBIGUOUS_CLOSING_PUNCT or first_ch in CLOSING_PUNCT and not ws_after_last:
                out.append("")
            else:
                out.append(" ")
            out.append(stripped_tail)

    return "".join(out)
