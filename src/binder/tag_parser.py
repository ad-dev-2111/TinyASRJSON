"""Forgiving two-step inline tag parser for noisy ASR outputs (LLD 03 Section 4)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.common.tags import (
    CLOSING_PUNCT,
    OPENING_PUNCT,
    TAG_TOKEN_RE,
    UNIVERSAL_TAG_NAMES,
)

_UNIVERSAL_NAME_SET: frozenset[str] = frozenset(UNIVERSAL_TAG_NAMES)
_AUTO_CLOSE_PUNCT_RE: re.Pattern[str] = re.compile(r"[.,?!;]")
_WORD_RE: re.Pattern[str] = re.compile(r"\S+")


@dataclass
class ExtractedSpan:
    """Entity span extracted from an inline-tagged transcript."""

    tag: str
    text: str
    start_char: int
    end_char: int
    context: str


def _has_matching_close_before_next_open(
    tokens: list[tuple[str, str]],
    start_idx: int,
    tag_name: str,
) -> bool:
    """Return True if ``[/tag_name]`` appears before the next open tag."""
    for kind, value in tokens[start_idx + 1 :]:
        if kind == "open":
            return False
        if kind == "close" and value == tag_name:
            return True
    return False


def _tokenize_raw(tagged_text: str) -> list[tuple[str, str]]:
    """Split text into ``("text", s)``, ``("open", NAME)``, and ``("close", NAME)``."""
    tokens: list[tuple[str, str]] = []
    cursor = 0

    for match in TAG_TOKEN_RE.finditer(tagged_text):
        start, end = match.start(), match.end()
        if start > cursor:
            tokens.append(("text", tagged_text[cursor:start]))

        raw_tok = match.group(0)
        is_close = raw_tok.startswith("[/")
        name = raw_tok[2:-1] if is_close else raw_tok[1:-1]
        upper_name = name.upper()
        if upper_name in _UNIVERSAL_NAME_SET:
            tokens.append(("close" if is_close else "open", upper_name))
        # Unknown bracketed tag-like tokens are stripped so brackets don't leak.
        cursor = end

    if cursor < len(tagged_text):
        tokens.append(("text", tagged_text[cursor:]))
    return tokens


def _sanitize_tokens(tokens: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Two-step sanitization: auto-close dangling opens and strip orphan closes.

    1. Auto-close a dangling ``[TAG]`` at the next ``[``, at sentence
       punctuation (``.``, ``,``, ``?``, ``!``, ``;``) when no matching
       ``[/TAG]`` occurs before the next open tag, or at end-of-string.
    2. Strip orphan ``[/TAG]`` with no matching open tag; treat mismatched
       closing tags as closing the currently active open tag cleanly.
    """
    sanitized: list[tuple[str, str]] = []
    active_tag: str | None = None
    auto_close_on_punct = False

    for idx, (kind, value) in enumerate(tokens):
        if kind == "open":
            if active_tag is not None:
                # Auto-close previous unclosed/nested open tag before opening the new one.
                sanitized.append(("close", active_tag))
            active_tag = value
            auto_close_on_punct = not _has_matching_close_before_next_open(
                tokens, idx, value
            )
            sanitized.append(("open", value))
        elif kind == "close":
            if active_tag is None:
                # Orphan closing tag: strip it.
                continue
            # Close active tag cleanly even if tag name was swapped/mismatched.
            sanitized.append(("close", active_tag))
            active_tag = None
            auto_close_on_punct = False
        else:
            if active_tag is not None and auto_close_on_punct:
                punct_match = _AUTO_CLOSE_PUNCT_RE.search(value)
                if punct_match is not None:
                    p_idx = punct_match.start()
                    if p_idx > 0:
                        sanitized.append(("text", value[:p_idx]))
                    sanitized.append(("close", active_tag))
                    active_tag = None
                    auto_close_on_punct = False
                    tail = value[p_idx:]
                    if tail:
                        sanitized.append(("text", tail))
                    continue
            sanitized.append(("text", value))

    if active_tag is not None:
        sanitized.append(("close", active_tag))

    return sanitized


def _extract_context(
    clean_text: str,
    word_matches: list[re.Match[str]],
    start_char: int,
    end_char: int,
    context_window: int,
) -> str:
    """Return ``clean_text`` slice covering the span and ±``context_window`` words."""
    if not word_matches:
        return clean_text[start_char:end_char]

    first_idx: int | None = None
    last_idx: int | None = None
    for i, m in enumerate(word_matches):
        if m.end() > start_char and m.start() < end_char:
            if first_idx is None:
                first_idx = i
            last_idx = i

    if first_idx is None or last_idx is None:
        return clean_text[start_char:end_char]

    ctx_start = max(0, first_idx - max(0, context_window))
    ctx_end = min(len(word_matches), last_idx + 1 + max(0, context_window))
    return clean_text[word_matches[ctx_start].start() : word_matches[ctx_end - 1].end()]


class ForgivingTagParser:
    """Forgiving parser converting noisy inline-tagged ASR text into clean text + spans."""

    def parse(
        self, tagged_text: str, context_window: int = 4
    ) -> tuple[str, list[ExtractedSpan]]:
        """Sanitize and parse ``tagged_text`` into ``(clean_text, spans)``."""
        if not tagged_text or not tagged_text.strip():
            return "", []

        tokens = _tokenize_raw(tagged_text)
        sanitized = _sanitize_tokens(tokens)

        clean_parts: list[str] = []
        clean_len = 0
        pending_space = False
        last_char = ""

        # Track open span raw content without leaking extra outer whitespace.
        active_tag: str | None = None
        active_parts: list[str] = []
        raw_spans: list[tuple[str, str, int, int]] = []

        def emit_chunk(chunk: str) -> None:
            nonlocal clean_len, pending_space, last_char
            if not chunk:
                return
            stripped_l = chunk.lstrip(" \t")
            had_leading_ws = len(stripped_l) < len(chunk)
            if not stripped_l:
                if clean_len > 0:
                    pending_space = True
                return

            if (pending_space or had_leading_ws) and clean_len > 0:
                first_ch = stripped_l[0]
                if (
                    first_ch not in CLOSING_PUNCT
                    and first_ch not in "\r\n"
                    and last_char not in OPENING_PUNCT
                    and last_char not in "\r\n"
                ):
                    clean_parts.append(" ")
                    clean_len += 1

            # Collapse internal horizontal whitespace runs touching tags only on
            # edges; preserve original inner spacing.
            collapsed = stripped_l.rstrip(" \t")
            had_trailing_ws = len(collapsed) < len(stripped_l)
            clean_parts.append(collapsed)
            clean_len += len(collapsed)
            last_char = collapsed[-1]
            pending_space = had_trailing_ws

        for kind, value in sanitized:
            if kind == "open":
                active_tag = value
                active_parts = []
            elif kind == "close":
                if active_tag is not None:
                    span_text = "".join(active_parts).strip()
                    if span_text:
                        # Collapse leading ws boundary before emitting span_text.
                        before_len = clean_len
                        # Remember whether a space is needed right before the span.
                        need_space = (
                            pending_space
                            and before_len > 0
                            and span_text[0] not in CLOSING_PUNCT
                            and span_text[0] not in "\r\n"
                            and last_char not in OPENING_PUNCT
                            and last_char not in "\r\n"
                        )
                        if need_space:
                            clean_parts.append(" ")
                            clean_len += 1
                        span_start = clean_len
                        clean_parts.append(span_text)
                        clean_len += len(span_text)
                        span_end = clean_len
                        last_char = span_text[-1]
                        # Preserve whether trailing whitespace existed inside the span.
                        raw_joined = "".join(active_parts)
                        pending_space = raw_joined[-1:] in (" ", "\t")
                        raw_spans.append((active_tag, span_text, span_start, span_end))
                    active_tag = None
                    active_parts = []
            else:
                if active_tag is not None:
                    active_parts.append(value)
                else:
                    emit_chunk(value)

        clean_text = "".join(clean_parts)
        # Re-normalize any stray double space inside plain-text chunks? Keep exact
        # offsets computed above, so clean_text[s:e] == span.text is guaranteed.
        word_matches = list(_WORD_RE.finditer(clean_text))

        spans = [
            ExtractedSpan(
                tag=tag,
                text=text,
                start_char=start_char,
                end_char=end_char,
                context=_extract_context(
                    clean_text, word_matches, start_char, end_char, context_window
                ),
            )
            for tag, text, start_char, end_char in raw_spans
        ]
        return clean_text, spans
