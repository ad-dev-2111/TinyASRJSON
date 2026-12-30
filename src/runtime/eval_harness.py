"""Evaluation harness for TinyASRJSON runtime & binder (LLD 04).

Computes all 5 LLD 04 metrics and checks KPI gates:
1. Clean Transcript WER (and optional delta vs base ASR transcript)
2. Universal Span F1 on ``(tag_type, normalized_span_text)``
3. End-to-End Slot-Filling Accuracy (recursive over nested dicts)
4. JSON Schema Validity Rate (``jsonschema.validate``)
5. Latency (p50/p95 ``asr_ms``, ``bind_ms``, ``total_ms``) and Peak RSS (MB)

Supports two evaluation modes:
- ``--mode engine``: runs full audio -> ASR -> binder -> schema validation pipeline.
- ``--mode tagged-transcript``: runs binder directly on pre-tagged transcripts
  (enables Stage 2+3 benchmarking before GPU fine-tuning finishes).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import resource
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np

from src.common.tags import UNIVERSAL_TAG_NAMES, strip_tags

_TAG_NAME_SET = frozenset(UNIVERSAL_TAG_NAMES)
_SPAN_RE = re.compile(
    r"\[(" + "|".join(re.escape(name) for name in UNIVERSAL_TAG_NAMES) + r")\](.*?)\[/\1\]",
    re.DOTALL,
)
_WS_RE = re.compile(r"\s+")
_PUNCT_WORD_RE = re.compile(r"[^\w\s']")
_EDGE_PUNCT_RE = re.compile(r"^[\s.,!?;:\"'`()\[\]{}]+|[\s.,!?;:\"'`()\[\]{}]+$")

KPI_GATES: dict[str, float] = {
    "wer_delta_max": 0.015,        # <= +1.5 percentage points (0.015 absolute WER)
    "span_f1_min": 0.85,           # >= 0.85
    "slot_accuracy_min": 0.80,     # >= 0.80
    "schema_validity_min": 1.00,   # == 100%
    "latency_p95_max_ms": 500.0,   # < 500 ms
    "peak_rss_max_mb": 150.0,      # < 150 MB
}


def normalize_text(text: str) -> str:
    """Normalize transcript text for WER and string slot matching."""
    cleaned = strip_tags(text or "")
    cleaned = cleaned.lower()
    cleaned = _PUNCT_WORD_RE.sub(" ", cleaned)
    cleaned = _WS_RE.sub(" ", cleaned).strip()
    return cleaned


def normalize_span_text(text: str) -> str:
    """Normalize span text while preserving meaningful internal punctuation (e.g. email/phone)."""
    cleaned = strip_tags(text or "").lower()
    cleaned = _WS_RE.sub(" ", cleaned).strip()
    cleaned = _EDGE_PUNCT_RE.sub("", cleaned)
    return _WS_RE.sub(" ", cleaned).strip()


def word_edit_distance(ref_words: list[str], hyp_words: list[str]) -> int:
    """Compute Levenshtein word edit distance between reference and hypothesis."""
    n = len(ref_words)
    m = len(hyp_words)
    if n == 0:
        return m
    if m == 0:
        return n

    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        r_word = ref_words[i - 1]
        for j in range(1, m + 1):
            cost = 0 if r_word == hyp_words[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,       # deletion
                curr[j - 1] + 1,   # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev, curr = curr, prev
    return prev[m]


def compute_wer_stats(reference: str, hypothesis: str) -> tuple[int, int]:
    """Return ``(edit_distance, num_ref_words)`` after tag stripping & normalization."""
    ref_words = normalize_text(reference).split()
    hyp_words = normalize_text(hypothesis).split()
    return word_edit_distance(ref_words, hyp_words), len(ref_words)


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute utterance-level WER between reference and hypothesis."""
    dist, n_ref = compute_wer_stats(reference, hypothesis)
    if n_ref == 0:
        return 0.0 if dist == 0 else 1.0
    return dist / n_ref


def extract_tagged_spans(tagged_text: str) -> list[tuple[str, str]]:
    """Extract ``(tag_type, normalized_span_text)`` pairs from inline-tagged text."""
    if not tagged_text:
        return []
    spans: list[tuple[str, str]] = []
    for match in _SPAN_RE.finditer(tagged_text):
        tag_type = match.group(1)
        if tag_type not in _TAG_NAME_SET:
            continue
        norm = normalize_span_text(match.group(2))
        if norm:
            spans.append((tag_type, norm))
    return spans


def compute_span_counts(ref_tagged: str, hyp_tagged: str) -> tuple[int, int, int]:
    """Return ``(tp, fp, fn)`` using exact multiset match on ``(tag_type, normalized_text)``."""
    ref_counter = Counter(extract_tagged_spans(ref_tagged))
    hyp_counter = Counter(extract_tagged_spans(hyp_tagged))
    tp = sum((ref_counter & hyp_counter).values())
    fp = sum(hyp_counter.values()) - tp
    fn = sum(ref_counter.values()) - tp
    return tp, fp, fn


def compute_span_f1(ref_tagged: str, hyp_tagged: str) -> float:
    """Compute span F1 for a single utterance."""
    tp, fp, fn = compute_span_counts(ref_tagged, hyp_tagged)
    if tp == 0 and fp == 0 and fn == 0:
        return 1.0
    denom = 2 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


def token_f1(ref: str, hyp: str) -> float:
    """Compute bag-of-tokens F1 between two normalized strings."""
    ref_tokens = normalize_text(ref).split()
    hyp_tokens = normalize_text(hyp).split()
    if not ref_tokens and not hyp_tokens:
        return 1.0
    if not ref_tokens or not hyp_tokens:
        return 0.0
    rc = Counter(ref_tokens)
    hc = Counter(hyp_tokens)
    overlap = sum((rc & hc).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(hyp_tokens)
    recall = overlap / len(ref_tokens)
    return 2.0 * precision * recall / (precision + recall)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def values_match(expected: Any, predicted: Any, field_schema: dict[str, Any] | None = None) -> bool:
    """Compare leaf slot values using LLD 04 matching rules.

    - Exact match for booleans, numbers (float tolerance 1e-6), and enum fields.
    - Normalized exact match OR token F1 >= 0.8 for strings.
    - Exact equality for ``None``.
    """
    if expected is None:
        return predicted is None
    if predicted is None:
        return False

    if field_schema and "enum" in field_schema:
        return predicted == expected

    if isinstance(expected, bool):
        return isinstance(predicted, bool) and predicted is expected

    if _is_number(expected):
        return _is_number(predicted) and math.isclose(
            float(expected), float(predicted), rel_tol=1e-6, abs_tol=1e-6
        )

    if isinstance(expected, str):
        if not isinstance(predicted, str):
            return False
        exp_norm = normalize_text(expected)
        pred_norm = normalize_text(predicted)
        if exp_norm == pred_norm:
            return True
        return token_f1(expected, predicted) >= 0.8

    if isinstance(expected, list):
        if not isinstance(predicted, list) or len(expected) != len(predicted):
            return False
        item_schema = field_schema.get("items") if isinstance(field_schema, dict) else None
        return all(
            values_match(e, p, item_schema if isinstance(item_schema, dict) else None)
            for e, p in zip(expected, predicted)
        )

    return expected == predicted


def compute_slot_counts(
    expected: dict[str, Any],
    predicted: dict[str, Any],
    schema: dict[str, Any] | None = None,
) -> tuple[int, int]:
    """Recursively count ``(matched_slots, total_slots)`` across nested dicts."""
    properties = schema.get("properties", {}) if isinstance(schema, dict) else {}
    matched = 0
    total = 0

    for key, exp_val in expected.items():
        field_schema = properties.get(key) if isinstance(properties, dict) else None
        pred_val = predicted.get(key) if isinstance(predicted, dict) else None

        if isinstance(exp_val, dict):
            sub_pred = pred_val if isinstance(pred_val, dict) else {}
            sub_m, sub_t = compute_slot_counts(
                exp_val,
                sub_pred,
                field_schema if isinstance(field_schema, dict) else None,
            )
            matched += sub_m
            total += sub_t
        else:
            total += 1
            if values_match(
                exp_val,
                pred_val,
                field_schema if isinstance(field_schema, dict) else None,
            ):
                matched += 1

    return matched, total


def compute_slot_accuracy(
    expected: dict[str, Any],
    predicted: dict[str, Any],
    schema: dict[str, Any] | None = None,
) -> float:
    """Compute slot-filling accuracy in [0.0, 1.0]."""
    matched, total = compute_slot_counts(expected, predicted, schema)
    if total == 0:
        return 1.0
    return matched / total


def validate_json_schema(data: Any, schema: dict[str, Any]) -> tuple[bool, list[str]]:
    """Validate ``data`` strictly using ``jsonschema.validate()``."""
    try:
        jsonschema.validate(instance=data, schema=schema)
        return True, []
    except jsonschema.ValidationError as exc:
        return False, [exc.message]
    except jsonschema.SchemaError as exc:
        return False, [f"Invalid schema: {exc.message}"]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), pct))


def get_peak_rss_mb() -> float:
    """Return process peak RSS in MiB (Linux ``ru_maxrss`` is in KiB)."""
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(rss_kb) / (1024.0 * 1024.0)
    return float(rss_kb) / 1024.0


def evaluate_kpi_gates(metrics: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Check computed metrics against LLD 04 KPI gates."""
    wer_delta = metrics.get("wer_delta")
    if wer_delta is None:
        wer_gate = {"value": None, "threshold": f"<= +{KPI_GATES['wer_delta_max']:.3f}", "status": "N/A"}
    else:
        wer_gate = {
            "value": wer_delta,
            "threshold": f"<= +{KPI_GATES['wer_delta_max']:.3f}",
            "status": "PASS" if wer_delta <= KPI_GATES["wer_delta_max"] else "FAIL",
        }

    return {
        "wer_delta": wer_gate,
        "span_f1": {
            "value": metrics["span_f1"],
            "threshold": f">= {KPI_GATES['span_f1_min']:.2f}",
            "status": "PASS" if metrics["span_f1"] >= KPI_GATES["span_f1_min"] else "FAIL",
        },
        "slot_accuracy": {
            "value": metrics["slot_accuracy"],
            "threshold": f">= {KPI_GATES['slot_accuracy_min']:.2f}",
            "status": "PASS" if metrics["slot_accuracy"] >= KPI_GATES["slot_accuracy_min"] else "FAIL",
        },
        "schema_validity_rate": {
            "value": metrics["schema_validity_rate"],
            "threshold": f"== {KPI_GATES['schema_validity_min'] * 100:.0f}%",
            "status": "PASS" if metrics["schema_validity_rate"] >= KPI_GATES["schema_validity_min"] else "FAIL",
        },
        "latency_p95_total_ms": {
            "value": metrics["latency"]["total_ms"]["p95"],
            "threshold": f"< {KPI_GATES['latency_p95_max_ms']:.0f} ms",
            "status": "PASS" if metrics["latency"]["total_ms"]["p95"] < KPI_GATES["latency_p95_max_ms"] else "FAIL",
        },
        "peak_rss_mb": {
            "value": metrics["peak_rss_mb"],
            "threshold": f"< {KPI_GATES['peak_rss_max_mb']:.0f} MB",
            "status": "PASS" if metrics["peak_rss_mb"] < KPI_GATES["peak_rss_max_mb"] else "FAIL",
        },
    }


def load_jsonl_dataset(path: str | Path) -> list[dict[str, Any]]:
    """Load non-empty JSONL benchmark rows."""
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
    return records


def _load_audio_file(audio_path: str | Path) -> tuple[np.ndarray, int]:
    import soundfile as sf

    wav, sr = sf.read(str(audio_path), dtype="float32")
    return np.asarray(wav), int(sr)


def _spans_to_tagged_pairs(raw_spans: list[dict[str, Any]]) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for sp in raw_spans:
        tag = sp.get("tag") or sp.get("type") or sp.get("label") or ""
        text = sp.get("text") or sp.get("value") or ""
        if tag and text:
            norm = normalize_span_text(str(text))
            if norm:
                pairs.append((str(tag), norm))
    return pairs


def evaluate_dataset(
    records: list[dict[str, Any]],
    *,
    mode: str = "tagged-transcript",
    engine: Any | None = None,
    extractor: Any | None = None,
    enable_fallback: bool = True,
) -> dict[str, Any]:
    """Evaluate a benchmark dataset and return structured metrics + KPI gate results.

    Expected JSONL record fields:
    - ``schema`` (dict): target JSON Schema
    - ``reference_transcript`` or ``reference_tagged_transcript`` (str)
    - ``expected_data`` (dict): ground-truth extracted JSON object
    - ``base_asr_transcript`` (optional str): baseline ASR transcript for WER delta
    - ``tagged_transcript`` (str, required in ``tagged-transcript`` mode)
    - ``audio_path`` (str, required in ``engine`` mode) or ``audio`` (np.ndarray) + ``sample_rate``
    """
    if mode not in {"engine", "tagged-transcript"}:
        raise ValueError(f"Unsupported evaluation mode: {mode!r}")
    if mode == "engine" and engine is None:
        raise ValueError("engine must be provided when mode='engine'")
    if mode == "tagged-transcript" and extractor is None:
        raise ValueError("extractor must be provided when mode='tagged-transcript'")

    total_wer_dist = 0
    total_ref_words = 0
    base_wer_dist = 0
    base_ref_words = 0
    has_base_wer = False

    span_tp = 0
    span_fp = 0
    span_fn = 0

    slot_matched = 0
    slot_total = 0

    schema_valid_count = 0
    asr_latencies: list[float] = []
    bind_latencies: list[float] = []
    total_latencies: list[float] = []
    per_sample: list[dict[str, Any]] = []

    for idx, rec in enumerate(records):
        schema = rec.get("schema", {})
        ref_tagged = rec.get("reference_tagged_transcript") or rec.get("tagged_transcript") or ""
        ref_clean = rec.get("reference_transcript") or strip_tags(ref_tagged)
        expected_data = rec.get("expected_data")
        base_asr = rec.get("base_asr_transcript")

        if mode == "engine":
            assert engine is not None
            if "audio" in rec:
                audio = np.asarray(rec["audio"])
                sr = int(rec.get("sample_rate", 16000))
            elif "audio_path" in rec:
                audio, sr = _load_audio_file(rec["audio_path"])
            else:
                raise ValueError(f"Record {idx} missing 'audio_path' or 'audio' for engine mode")

            out = engine.extract(audio, schema, sample_rate=sr, enable_fallback=enable_fallback)
            hyp_transcript = out["transcript"]
            pred_data = out["data"]
            meta = out.get("meta", {})
            hyp_tagged = meta.get("tagged_transcript", rec.get("tagged_transcript", ""))
            raw_spans = meta.get("raw_spans", [])
            asr_ms = float(meta.get("asr_ms", 0.0))
            bind_ms = float(meta.get("bind_ms", 0.0))
            total_ms = float(meta.get("total_ms", asr_ms + bind_ms))
        else:
            assert extractor is not None
            hyp_tagged = rec.get("tagged_transcript", "")
            t0 = time.perf_counter()
            out = extractor.extract(hyp_tagged, schema, enable_fallback=enable_fallback)
            bind_ms = (time.perf_counter() - t0) * 1000.0
            asr_ms = 0.0
            total_ms = bind_ms
            hyp_transcript = out["transcript"]
            pred_data = out["data"]
            raw_spans = out.get("raw_spans", [])

        asr_latencies.append(asr_ms)
        bind_latencies.append(bind_ms)
        total_latencies.append(total_ms)

        # 1. WER
        dist, n_ref = compute_wer_stats(ref_clean, hyp_transcript)
        total_wer_dist += dist
        total_ref_words += n_ref
        if base_asr is not None:
            has_base_wer = True
            b_dist, b_ref = compute_wer_stats(ref_clean, base_asr)
            base_wer_dist += b_dist
            base_ref_words += b_ref

        # 2. Span F1
        if hyp_tagged:
            tp, fp, fn = compute_span_counts(ref_tagged, hyp_tagged)
        else:
            ref_counter = Counter(extract_tagged_spans(ref_tagged))
            hyp_counter = Counter(_spans_to_tagged_pairs(raw_spans))
            tp = sum((ref_counter & hyp_counter).values())
            fp = sum(hyp_counter.values()) - tp
            fn = sum(ref_counter.values()) - tp
        span_tp += tp
        span_fp += fp
        span_fn += fn

        # 3. Slot accuracy
        s_matched, s_total = (0, 0)
        if isinstance(expected_data, dict):
            s_matched, s_total = compute_slot_counts(
                expected_data,
                pred_data if isinstance(pred_data, dict) else {},
                schema if isinstance(schema, dict) else None,
            )
            slot_matched += s_matched
            slot_total += s_total

        # 4. Schema validity
        is_valid, val_errors = validate_json_schema(pred_data, schema)
        if is_valid:
            schema_valid_count += 1

        per_sample.append(
            {
                "index": idx,
                "id": rec.get("id", str(idx)),
                "wer": (dist / n_ref) if n_ref > 0 else 0.0,
                "span_f1": (
                    (2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 1.0
                ),
                "slot_matched": s_matched,
                "slot_total": s_total,
                "schema_valid": is_valid,
                "validation_errors": val_errors,
                "asr_ms": asr_ms,
                "bind_ms": bind_ms,
                "total_ms": total_ms,
            }
        )

    n = len(records)
    wer = (total_wer_dist / total_ref_words) if total_ref_words > 0 else 0.0
    base_wer = (
        (base_wer_dist / base_ref_words)
        if (has_base_wer and base_ref_words > 0)
        else None
    )
    wer_delta = (wer - base_wer) if base_wer is not None else None

    span_prec = (span_tp / (span_tp + span_fp)) if (span_tp + span_fp) > 0 else 1.0
    span_rec = (span_tp / (span_tp + span_fn)) if (span_tp + span_fn) > 0 else 1.0
    span_f1 = (
        (2.0 * span_tp / (2 * span_tp + span_fp + span_fn))
        if (2 * span_tp + span_fp + span_fn) > 0
        else 1.0
    )

    slot_acc = (slot_matched / slot_total) if slot_total > 0 else 1.0
    schema_validity_rate = (schema_valid_count / n) if n > 0 else 1.0
    peak_rss_mb = get_peak_rss_mb()

    metrics: dict[str, Any] = {
        "mode": mode,
        "num_samples": n,
        "wer": wer,
        "base_wer": base_wer,
        "wer_delta": wer_delta,
        "span_precision": span_prec,
        "span_recall": span_rec,
        "span_f1": span_f1,
        "slot_accuracy": slot_acc,
        "slot_matched": slot_matched,
        "slot_total": slot_total,
        "schema_validity_rate": schema_validity_rate,
        "schema_valid_count": schema_valid_count,
        "latency": {
            "asr_ms": {
                "p50": _percentile(asr_latencies, 50),
                "p95": _percentile(asr_latencies, 95),
            },
            "bind_ms": {
                "p50": _percentile(bind_latencies, 50),
                "p95": _percentile(bind_latencies, 95),
            },
            "total_ms": {
                "p50": _percentile(total_latencies, 50),
                "p95": _percentile(total_latencies, 95),
            },
        },
        "peak_rss_mb": peak_rss_mb,
    }

    gates = evaluate_kpi_gates(metrics)
    overall_pass = all(g["status"] in {"PASS", "N/A"} for g in gates.values())

    return {
        "metrics": metrics,
        "gates": gates,
        "overall_status": "PASS" if overall_pass else "FAIL",
        "samples": per_sample,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    """Format evaluation metrics and KPI gate results as a Markdown summary table."""
    m = report["metrics"]
    g = report["gates"]

    def _fmt_val(key: str) -> str:
        val = g[key]["value"]
        if val is None:
            return "N/A"
        if key == "wer_delta":
            return f"{val * 100:+.2f}%"
        if key == "schema_validity_rate":
            return f"{val * 100:.1f}%"
        if key in {"span_f1", "slot_accuracy"}:
            return f"{val:.4f}"
        if key == "latency_p95_total_ms":
            return f"{val:.2f} ms"
        if key == "peak_rss_mb":
            return f"{val:.2f} MB"
        return str(val)

    lines = [
        "# TinyASRJSON Evaluation Report",
        "",
        f"- **Mode**: `{m['mode']}`",
        f"- **Samples**: {m['num_samples']}",
        f"- **Overall KPI Status**: **{report['overall_status']}**",
        f"- **Clean Transcript WER**: {m['wer'] * 100:.2f}%",
        f"- **Span Precision / Recall / F1**: {m['span_precision']:.4f} / {m['span_recall']:.4f} / {m['span_f1']:.4f}",
        f"- **Slot Accuracy**: {m['slot_accuracy']:.4f} ({m['slot_matched']}/{m['slot_total']})",
        (
            f"- **Latency (p50 / p95)**: ASR {m['latency']['asr_ms']['p50']:.2f} / {m['latency']['asr_ms']['p95']:.2f} ms, "
            f"Bind {m['latency']['bind_ms']['p50']:.2f} / {m['latency']['bind_ms']['p95']:.2f} ms, "
            f"Total {m['latency']['total_ms']['p50']:.2f} / {m['latency']['total_ms']['p95']:.2f} ms"
        ),
        "",
        "| Metric | Value | KPI Gate | Status |",
        "| :--- | ---: | :--- | :---: |",
        f"| WER Delta vs Base | {_fmt_val('wer_delta')} | {g['wer_delta']['threshold']} | {g['wer_delta']['status']} |",
        f"| Universal Span F1 | {_fmt_val('span_f1')} | {g['span_f1']['threshold']} | {g['span_f1']['status']} |",
        f"| Slot-Filling Accuracy | {_fmt_val('slot_accuracy')} | {g['slot_accuracy']['threshold']} | {g['slot_accuracy']['status']} |",
        f"| JSON Schema Validity | {_fmt_val('schema_validity_rate')} | {g['schema_validity_rate']['threshold']} | {g['schema_validity_rate']['status']} |",
        f"| Total Latency (p95) | {_fmt_val('latency_p95_total_ms')} | {g['latency_p95_total_ms']['threshold']} | {g['latency_p95_total_ms']['status']} |",
        f"| Peak RSS | {_fmt_val('peak_rss_mb')} | {g['peak_rss_mb']['threshold']} | {g['peak_rss_mb']['status']} |",
        "",
    ]
    return "\n".join(lines)


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TinyASRJSON LLD 04 evaluation harness.")
    parser.add_argument("--dataset", required=True, help="Path to JSONL benchmark dataset.")
    parser.add_argument(
        "--mode",
        choices=("engine", "tagged-transcript"),
        default="tagged-transcript",
        help="Evaluation mode (default: tagged-transcript).",
    )
    parser.add_argument("--potion-dir", required=True, help="Path to INT8 Potion2M binder directory.")
    parser.add_argument("--tinyasr-model", default=None, help="Path to .tzf.gz model (required in engine mode).")
    parser.add_argument("--lib-path", default=None, help="Optional path to libtinyasr.so.")
    parser.add_argument("--threshold", type=float, default=0.28, help="Binder match threshold.")
    parser.add_argument("--fallback-threshold", type=float, default=0.45, help="Binder fallback threshold.")
    parser.add_argument("--disable-fallback", action="store_true", help="Disable binder fallback matching.")
    parser.add_argument("--output-json", default=None, help="Write JSON report to this path.")
    parser.add_argument("--output-md", default=None, help="Write Markdown report to this path.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)

    records = load_jsonl_dataset(args.dataset)

    if args.mode == "engine":
        if not args.tinyasr_model:
            parser.error("--tinyasr-model is required when --mode engine")
        from src.runtime.engine import VoiceToJsonEngine

        engine = VoiceToJsonEngine(
            args.tinyasr_model,
            args.potion_dir,
            lib_path=args.lib_path,
            threshold=args.threshold,
            fallback_threshold=args.fallback_threshold,
        )
        try:
            report = evaluate_dataset(
                records,
                mode="engine",
                engine=engine,
                enable_fallback=not args.disable_fallback,
            )
        finally:
            engine.close()
    else:
        from src.binder.embedder import Int8StaticEmbedder
        from src.binder.extractor import VoiceSchemaExtractor

        embedder = Int8StaticEmbedder(args.potion_dir)
        extractor = VoiceSchemaExtractor(
            embedder,
            threshold=args.threshold,
            fallback_threshold=args.fallback_threshold,
        )
        report = evaluate_dataset(
            records,
            mode="tagged-transcript",
            extractor=extractor,
            enable_fallback=not args.disable_fallback,
        )

    md = render_markdown_report(report)
    if args.output_json:
        out_json = Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.output_md:
        out_md = Path(args.output_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")

    print(md)
    return 0 if report["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
