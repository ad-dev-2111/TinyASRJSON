"""Contextual schema binder and zero-shot untagged fallback for LLD 03."""

from __future__ import annotations

import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.binder.coercer import coerce_value
from src.binder.embedder import Int8StaticEmbedder
from src.binder.schema_flatten import SchemaField, flatten_schema, unflatten_data
from src.binder.tag_parser import ExtractedSpan, ForgivingTagParser

DEFAULT_THRESHOLD = 0.28
DEFAULT_FALLBACK_THRESHOLD = 0.45
PRIOR_MATCH = 0.25
PRIOR_MISMATCH = -0.35

_TOKEN_RE = re.compile(r"[A-Za-z0-9₹$€£¥'+._-]+")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "get",
        "has",
        "have",
        "he",
        "her",
        "his",
        "i",
        "in",
        "is",
        "it",
        "kindly",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "please",
        "she",
        "so",
        "that",
        "the",
        "their",
        "them",
        "there",
        "this",
        "to",
        "us",
        "was",
        "we",
        "were",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)


def type_compatibility_prior(field: SchemaField, tag: str) -> float:
    """Compute HLD Section 4.3 additive compatibility prior ``P[f, s]``."""
    norm_tag = tag.strip("[]/").upper()
    field_type = (field.type or "string").strip().lower()
    if field_type == "array" and field.items_type:
        field_type = field.items_type.strip().lower()
    field_fmt = (field.format or "").strip().lower()

    if field_type in ("number", "integer"):
        return PRIOR_MATCH if norm_tag in {"MONEY", "NUM"} else PRIOR_MISMATCH
    if field_fmt == "date":
        return PRIOR_MATCH if norm_tag == "DATE" else PRIOR_MISMATCH
    if field_fmt == "time":
        return PRIOR_MATCH if norm_tag == "TIME" else PRIOR_MISMATCH
    if field_fmt == "email":
        return PRIOR_MATCH if norm_tag == "EMAIL" else PRIOR_MISMATCH
    if field_fmt == "phone":
        return PRIOR_MATCH if norm_tag == "PHONE" else PRIOR_MISMATCH
    return 0.0


def build_field_prompt(field: SchemaField) -> str:
    """Build semantic field description prompt for static embedding lookup."""
    path_words = field.path.replace(".", " ").replace("_", " ")
    return f"{path_words} {field.description} {field.format}".strip()


def build_span_prompt(span: ExtractedSpan) -> str:
    """Build contextualized span prompt from tag label and surrounding window."""
    return f"{span.tag.lower()} {span.context}".strip()


def _untagged_regions(clean_text: str, spans: list[ExtractedSpan]) -> list[str]:
    """Return contiguous substrings of ``clean_text`` outside all parsed spans."""
    if not clean_text:
        return []
    intervals: list[tuple[int, int]] = []
    n = len(clean_text)
    for span in spans:
        start = max(0, min(n, span.start_char))
        end = max(0, min(n, span.end_char))
        if end > start:
            intervals.append((start, end))
    if not intervals:
        return [clean_text]

    intervals.sort()
    merged: list[tuple[int, int]] = [intervals[0]]
    for start, end in intervals[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))

    regions: list[str] = []
    cursor = 0
    for start, end in merged:
        if start > cursor:
            seg = clean_text[cursor:start]
            if seg.strip():
                regions.append(seg)
        cursor = max(cursor, end)
    if cursor < n:
        tail = clean_text[cursor:]
        if tail.strip():
            regions.append(tail)
    return regions


def generate_untagged_ngrams(
    clean_text: str,
    spans: list[ExtractedSpan],
    min_n: int = 1,
    max_n: int = 3,
) -> list[str]:
    """Generate unique non-stopword 1..3-gram candidates from untagged regions."""
    candidates: list[str] = []
    seen: set[str] = set()

    for region in _untagged_regions(clean_text, spans):
        tokens: list[str] = []
        for match in _TOKEN_RE.finditer(region):
            tok = match.group(0).strip(".,!?;:()[]\"'")
            if tok and any(ch.isalnum() for ch in tok):
                tokens.append(tok)

        num_toks = len(tokens)
        for n in range(min_n, max_n + 1):
            for start in range(num_toks - n + 1):
                ngram_toks = tokens[start : start + n]
                lowered = [t.lower() for t in ngram_toks]
                # Exclude pure-stopword phrases and tiny non-numeric unigrams.
                if all(t in _STOPWORDS for t in lowered):
                    continue
                if n == 1 and len(ngram_toks[0]) < 2 and not ngram_toks[0].isdigit():
                    continue
                phrase = " ".join(ngram_toks)
                key = phrase.lower()
                if key not in seen:
                    seen.add(key)
                    candidates.append(phrase)

    return candidates


def _ensure_l2_normalized(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.size == 0:
        return arr
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, np.float32(1e-8))


class VoiceSchemaExtractor:
    """Bind inline-tagged ASR transcripts into typed JSON matching any schema."""

    def __init__(
        self,
        embedder: Int8StaticEmbedder | str | Path,
        threshold: float = DEFAULT_THRESHOLD,
        fallback_threshold: float = DEFAULT_FALLBACK_THRESHOLD,
        use_hungarian: bool = True,
    ) -> None:
        if isinstance(embedder, (str, Path)):
            self.embedder = Int8StaticEmbedder(embedder)
        else:
            self.embedder = embedder
        self.threshold = float(threshold)
        self.fallback_threshold = float(fallback_threshold)
        self.use_hungarian = use_hungarian
        self.parser = ForgivingTagParser()

    def _assign_scalars(
        self,
        score_matrix: np.ndarray,
        scalar_indices: list[int],
        fields: list[SchemaField],
        spans: list[ExtractedSpan],
        flat_data: dict[str, Any],
        consumed_spans: set[int],
    ) -> None:
        if not scalar_indices or not spans:
            return
        sub = score_matrix[scalar_indices, :]
        if self.use_hungarian:
            # Zero out pairs below threshold so optimal assignment never trades
            # a valid match for an invalid one that still gets dropped later.
            reward = np.where(sub >= self.threshold, sub, 0.0)
            row_ind, col_ind = linear_sum_assignment(-reward)
            pairs = sorted(
                (
                    (float(sub[r, c]), scalar_indices[r], int(c))
                    for r, c in zip(row_ind, col_ind)
                    if sub[r, c] >= self.threshold
                ),
                key=lambda item: item[0],
                reverse=True,
            )
            for _, f_idx, s_idx in pairs:
                field = fields[f_idx]
                coerced = coerce_value(spans[s_idx].text, field, embedder=self.embedder)
                flat_data[field.path] = coerced
                consumed_spans.add(s_idx)
        else:
            candidates: list[tuple[float, int, int]] = []
            for r, f_idx in enumerate(scalar_indices):
                for s_idx in range(len(spans)):
                    sc = float(sub[r, s_idx])
                    if sc >= self.threshold:
                        candidates.append((sc, f_idx, s_idx))
            candidates.sort(key=lambda item: item[0], reverse=True)
            used_fields: set[int] = set()
            for _, f_idx, s_idx in candidates:
                if f_idx in used_fields or s_idx in consumed_spans:
                    continue
                field = fields[f_idx]
                coerced = coerce_value(spans[s_idx].text, field, embedder=self.embedder)
                flat_data[field.path] = coerced
                used_fields.add(f_idx)
                consumed_spans.add(s_idx)

    def _assign_arrays(
        self,
        score_matrix: np.ndarray,
        array_indices: list[int],
        fields: list[SchemaField],
        spans: list[ExtractedSpan],
        flat_data: dict[str, Any],
        consumed_spans: set[int],
    ) -> None:
        if not array_indices or not spans:
            return
        for f_idx in array_indices:
            field = fields[f_idx]
            matched_indices = [
                s_idx
                for s_idx in range(len(spans))
                if s_idx not in consumed_spans and float(score_matrix[f_idx, s_idx]) >= self.threshold
            ]
            matched_indices.sort(key=lambda idx: (spans[idx].start_char, -float(score_matrix[f_idx, idx])))
            values: list[Any] = []
            for s_idx in matched_indices:
                coerced = coerce_value(spans[s_idx].text, field, embedder=self.embedder)
                if coerced is not None:
                    values.append(coerced)
            if values:
                flat_data[field.path] = values

    def _run_untagged_fallback(
        self,
        clean_text: str,
        spans: list[ExtractedSpan],
        fields: list[SchemaField],
        field_embs: np.ndarray,
        flat_data: dict[str, Any],
    ) -> None:
        missing_indices = [idx for idx, f in enumerate(fields) if flat_data.get(f.path) is None]
        if not missing_indices:
            return

        candidates = generate_untagged_ngrams(clean_text, spans, min_n=1, max_n=3)
        if not candidates:
            return

        cand_embs = _ensure_l2_normalized(self.embedder.encode(candidates))
        rem_embs = field_embs[missing_indices]
        sims = rem_embs @ cand_embs.T

        # Greedily match highest-similarity (field, candidate) pairs above fallback_threshold.
        scored_pairs: list[tuple[float, int, int]] = []
        for local_i in range(len(missing_indices)):
            for c_idx in range(len(candidates)):
                sim = float(sims[local_i, c_idx])
                if sim >= self.fallback_threshold:
                    scored_pairs.append((sim, missing_indices[local_i], c_idx))
        scored_pairs.sort(key=lambda item: item[0], reverse=True)

        assigned_fields: set[int] = set()
        used_cands: set[int] = set()
        for _, f_idx, c_idx in scored_pairs:
            if f_idx in assigned_fields or c_idx in used_cands:
                continue
            field = fields[f_idx]
            cand_text = candidates[c_idx]
            coerced = coerce_value(cand_text, field, embedder=self.embedder)
            if coerced is None:
                # Never assign an uncoerced/invalid value during fallback.
                continue
            if field.type == "array":
                flat_data[field.path] = [coerced]
            else:
                flat_data[field.path] = coerced
            assigned_fields.add(f_idx)
            used_cands.add(c_idx)

    def extract(
        self,
        tagged_transcript: str,
        schema: dict[str, Any],
        enable_fallback: bool = True,
    ) -> dict[str, Any]:
        """Parse ``tagged_transcript`` and bind values to ``schema``."""
        clean_text, spans = self.parser.parse(tagged_transcript)
        fields = flatten_schema(schema)
        flat_data: dict[str, Any] = {f.path: None for f in fields}

        if not fields:
            return {
                "transcript": clean_text,
                "data": {},
                "raw_spans": [asdict(s) for s in spans],
            }

        field_prompts = [build_field_prompt(f) for f in fields]
        field_embs = _ensure_l2_normalized(self.embedder.encode(field_prompts))

        if spans:
            span_prompts = [build_span_prompt(s) for s in spans]
            span_embs = _ensure_l2_normalized(self.embedder.encode(span_prompts))
            prior = np.array(
                [
                    [type_compatibility_prior(f, s.tag) for s in spans]
                    for f in fields
                ],
                dtype=np.float32,
            )
            score_matrix = field_embs @ span_embs.T + prior

            scalar_indices = [i for i, f in enumerate(fields) if (f.type or "").lower() != "array"]
            array_indices = [i for i, f in enumerate(fields) if (f.type or "").lower() == "array"]
            consumed_spans: set[int] = set()

            self._assign_scalars(score_matrix, scalar_indices, fields, spans, flat_data, consumed_spans)
            self._assign_arrays(score_matrix, array_indices, fields, spans, flat_data, consumed_spans)

        if enable_fallback:
            self._run_untagged_fallback(clean_text, spans, fields, field_embs, flat_data)

        for field in fields:
            if (field.type or "").lower() == "array" and flat_data.get(field.path) is None:
                flat_data[field.path] = []

        return {
            "transcript": clean_text,
            "data": unflatten_data(flat_data, schema),
            "raw_spans": [asdict(s) for s in spans],
        }
