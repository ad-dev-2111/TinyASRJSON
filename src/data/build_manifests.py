"""Validate tagged audio metadata and build Lhotse manifests for LLD 1/2.

Produces gzipped Lhotse ``MonoCut`` JSONL manifests:
- ``train_synth_cuts.jsonl.gz``
- ``train_real_cuts.jsonl.gz``
- ``valid_cuts.jsonl.gz`` (combined validation splits from synth + real)

And writes ``mix.json`` in the flat mapping format consumed by upstream
``tinyasr_work/train/zipformer_v9a/train.py`` (``prepare_cuts.py`` / README):
``{"/abs/path/train_synth_cuts.jsonl.gz": 0.75, "/abs/path/train_real_cuts.jsonl.gz": 0.25}``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import soundfile as sf
from lhotse import CutSet, MonoCut, Recording, SupervisionSegment

from src.data.validate_tags import validate_roundtrip, validate_tagged_text

logger = logging.getLogger(__name__)

EXPECTED_SAMPLE_RATE = 16000
EXPECTED_CHANNELS = 1
DEFAULT_MIN_DURATION = 1.0
DEFAULT_MAX_DURATION = 20.0
DEFAULT_SYNTH_WEIGHT = 0.75

_VALID_SPLIT_ALIASES = frozenset({"valid", "dev", "val"})


def _resolve_audio_path(raw_path: str, base_dir: Path) -> Path:
    path = Path(raw_path)
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def _normalize_split(raw_split: Any) -> str | None:
    if raw_split is None or raw_split == "":
        return "train"
    if not isinstance(raw_split, str):
        return None
    norm = raw_split.strip().lower()
    if norm == "train":
        return "train"
    if norm in _VALID_SPLIT_ALIASES:
        return "valid"
    return None


def _build_cut(
    cut_id: str,
    audio_path: Path,
    text: str,
    language: str,
) -> MonoCut:
    recording = Recording.from_file(str(audio_path), recording_id=cut_id)
    supervision = SupervisionSegment(
        id=cut_id,
        recording_id=cut_id,
        start=0.0,
        duration=recording.duration,
        channel=0,
        text=text,
        language=language,
    )
    return MonoCut(
        id=cut_id,
        start=0.0,
        duration=recording.duration,
        channel=0,
        recording=recording,
        supervisions=[supervision],
    )


def load_and_validate_cuts(
    meta_path: Path,
    source_name: str,
    *,
    min_duration: float = DEFAULT_MIN_DURATION,
    max_duration: float = DEFAULT_MAX_DURATION,
    check_whitespace: bool = True,
    seen_train_ids: set[str] | None = None,
    seen_valid_ids: set[str] | None = None,
) -> tuple[list[MonoCut], list[MonoCut], dict[str, Any]]:
    """Load, validate, and convert a metadata JSONL file into Lhotse MonoCuts."""
    if not meta_path.is_file():
        raise FileNotFoundError(f"Metadata JSONL not found for '{source_name}': {meta_path}")

    train_cuts: list[MonoCut] = []
    valid_cuts: list[MonoCut] = []
    train_ids = seen_train_ids if seen_train_ids is not None else set()
    valid_ids = seen_valid_ids if seen_valid_ids is not None else set()
    rejected: Counter[str] = Counter()
    total = 0
    base_dir = meta_path.resolve().parent

    with meta_path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            total += 1

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                rejected["invalid_json"] += 1
                logger.warning("[%s:%d] Skipping invalid JSON: %s", source_name, line_no, exc)
                continue

            if not isinstance(record, dict):
                rejected["invalid_record_type"] += 1
                logger.warning(
                    "[%s:%d] Skipping non-object record (%s)",
                    source_name,
                    line_no,
                    type(record).__name__,
                )
                continue

            raw_id = record.get("id")
            if not isinstance(raw_id, str) or not raw_id.strip():
                rejected["missing_id"] += 1
                logger.warning("[%s:%d] Skipping record with missing/empty id", source_name, line_no)
                continue
            cut_id = raw_id.strip()

            split = _normalize_split(record.get("split"))
            if split is None:
                rejected["invalid_split"] += 1
                logger.warning(
                    "[%s:%d] Skipping %s: invalid split=%r",
                    source_name,
                    line_no,
                    cut_id,
                    record.get("split"),
                )
                continue

            target_seen = train_ids if split == "train" else valid_ids
            if cut_id in target_seen:
                rejected["duplicate_id"] += 1
                logger.warning(
                    "[%s:%d] Skipping %s: duplicate id in %s split",
                    source_name,
                    line_no,
                    cut_id,
                    split,
                )
                continue

            raw_text = record.get("text")
            if not isinstance(raw_text, str):
                rejected["missing_text"] += 1
                logger.warning("[%s:%d] Skipping %s: missing/non-string text", source_name, line_no, cut_id)
                continue

            clean_text = record.get("clean_text")
            if clean_text is not None:
                val_res = validate_roundtrip(
                    raw_text,
                    clean_text,
                    check_whitespace=check_whitespace,
                )
            else:
                val_res = validate_tagged_text(
                    raw_text,
                    check_whitespace=check_whitespace,
                )
            if not val_res.valid:
                rejected["invalid_tags"] += 1
                logger.warning(
                    "[%s:%d] Skipping %s: tag validation failed (%s)",
                    source_name,
                    line_no,
                    cut_id,
                    "; ".join(val_res.errors[:3]),
                )
                continue

            raw_audio_path = record.get("audio_path")
            if not isinstance(raw_audio_path, str) or not raw_audio_path.strip():
                rejected["missing_audio_path"] += 1
                logger.warning(
                    "[%s:%d] Skipping %s: missing/empty audio_path",
                    source_name,
                    line_no,
                    cut_id,
                )
                continue

            audio_path = _resolve_audio_path(raw_audio_path.strip(), base_dir)
            if not audio_path.is_file():
                rejected["missing_audio_file"] += 1
                logger.warning(
                    "[%s:%d] Skipping %s: audio file not found (%s)",
                    source_name,
                    line_no,
                    cut_id,
                    audio_path,
                )
                continue

            try:
                info = sf.info(str(audio_path))
            except RuntimeError as exc:
                rejected["unreadable_audio"] += 1
                logger.warning(
                    "[%s:%d] Skipping %s: unreadable audio (%s): %s",
                    source_name,
                    line_no,
                    cut_id,
                    audio_path,
                    exc,
                )
                continue

            if info.samplerate != EXPECTED_SAMPLE_RATE:
                rejected["wrong_sample_rate"] += 1
                logger.warning(
                    "[%s:%d] Skipping %s: samplerate=%d (expected %d)",
                    source_name,
                    line_no,
                    cut_id,
                    info.samplerate,
                    EXPECTED_SAMPLE_RATE,
                )
                continue

            if info.channels != EXPECTED_CHANNELS:
                rejected["wrong_channels"] += 1
                logger.warning(
                    "[%s:%d] Skipping %s: channels=%d (expected %d)",
                    source_name,
                    line_no,
                    cut_id,
                    info.channels,
                    EXPECTED_CHANNELS,
                )
                continue

            duration = float(info.duration)
            if not math.isfinite(duration):
                rejected["invalid_duration"] += 1
                logger.warning(
                    "[%s:%d] Skipping %s: non-finite duration=%r",
                    source_name,
                    line_no,
                    cut_id,
                    duration,
                )
                continue

            if duration < min_duration:
                rejected["too_short"] += 1
                logger.warning(
                    "[%s:%d] Skipping %s: duration=%.3fs < min_duration=%.3fs",
                    source_name,
                    line_no,
                    cut_id,
                    duration,
                    min_duration,
                )
                continue

            if duration > max_duration:
                rejected["too_long"] += 1
                logger.warning(
                    "[%s:%d] Skipping %s: duration=%.3fs > max_duration=%.3fs",
                    source_name,
                    line_no,
                    cut_id,
                    duration,
                    max_duration,
                )
                continue

            language = str(record.get("language") or "en")
            cut = _build_cut(
                cut_id=cut_id,
                audio_path=audio_path,
                text=raw_text,
                language=language,
            )
            target_seen.add(cut_id)
            if split == "train":
                train_cuts.append(cut)
            else:
                valid_cuts.append(cut)

    stats = {
        "source": source_name,
        "meta_path": str(meta_path.resolve()),
        "total": total,
        "train_accepted": len(train_cuts),
        "valid_accepted": len(valid_cuts),
        "rejected_total": sum(rejected.values()),
        "rejected_by_reason": dict(sorted(rejected.items())),
        "train_duration_sec": round(sum(c.duration for c in train_cuts), 3),
        "valid_duration_sec": round(sum(c.duration for c in valid_cuts), 3),
    }
    return train_cuts, valid_cuts, stats


def build_mix_config(
    synth_cuts_path: Path,
    synth_count: int,
    real_cuts_path: Path,
    real_count: int,
    synth_weight: float = DEFAULT_SYNTH_WEIGHT,
) -> dict[str, float]:
    """Build ``mix.json`` mapping absolute cuts path to sampling weight.

    Upstream ``zipformer_v9a/train.py`` (matching ``prepare_cuts.py`` and
    ``train/README.md``) iterates directly over ``mix.json`` keys as manifest
    paths and reads ``list(mix.values())`` as weights, rather than using the
    nested ``{"train": [{"name", "cuts", "weight"}]}`` sketch in draft LLD 02.
    """
    if not (0.0 <= synth_weight <= 1.0):
        raise ValueError(f"--synth-weight must be in [0.0, 1.0], got {synth_weight}")

    synth_abs = str(synth_cuts_path.resolve())
    real_abs = str(real_cuts_path.resolve())
    real_weight = round(1.0 - synth_weight, 6)

    mix: dict[str, float] = {}
    if synth_count > 0 and real_count > 0:
        mix[synth_abs] = synth_weight
        mix[real_abs] = real_weight
    elif synth_count > 0:
        logger.warning(
            "Real train manifest is empty (0 cuts); setting synth mix weight to 1.0."
        )
        mix[synth_abs] = 1.0
    elif real_count > 0:
        logger.warning(
            "Synthetic train manifest is empty (0 cuts); setting real mix weight to 1.0."
        )
        mix[real_abs] = 1.0
    else:
        logger.warning("Both synthetic and real train manifests are empty (0 cuts).")

    return mix


def build_manifests(
    synth_meta: Path,
    out_dir: Path,
    mix_out: Path,
    *,
    real_meta: Path | None = None,
    synth_weight: float = DEFAULT_SYNTH_WEIGHT,
    min_duration: float = DEFAULT_MIN_DURATION,
    max_duration: float = DEFAULT_MAX_DURATION,
    check_whitespace: bool = True,
) -> dict[str, Any]:
    """Build train/valid Lhotse manifests and ``mix.json`` from metadata JSONLs."""
    if min_duration < 0.0 or max_duration <= min_duration:
        raise ValueError(
            f"Invalid duration bounds: min={min_duration}, max={max_duration}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    mix_out.parent.mkdir(parents=True, exist_ok=True)

    seen_valid_ids: set[str] = set()
    train_synth_cuts, valid_synth_cuts, synth_stats = load_and_validate_cuts(
        synth_meta,
        "synth",
        min_duration=min_duration,
        max_duration=max_duration,
        check_whitespace=check_whitespace,
        seen_valid_ids=seen_valid_ids,
    )

    if real_meta is not None:
        train_real_cuts, valid_real_cuts, real_stats = load_and_validate_cuts(
            real_meta,
            "real",
            min_duration=min_duration,
            max_duration=max_duration,
            check_whitespace=check_whitespace,
            seen_valid_ids=seen_valid_ids,
        )
    else:
        train_real_cuts = []
        valid_real_cuts = []
        real_stats = {
            "source": "real",
            "meta_path": None,
            "total": 0,
            "train_accepted": 0,
            "valid_accepted": 0,
            "rejected_total": 0,
            "rejected_by_reason": {},
            "train_duration_sec": 0.0,
            "valid_duration_sec": 0.0,
        }

    valid_cuts = valid_synth_cuts + valid_real_cuts

    synth_cuts_path = (out_dir / "train_synth_cuts.jsonl.gz").resolve()
    real_cuts_path = (out_dir / "train_real_cuts.jsonl.gz").resolve()
    valid_cuts_path = (out_dir / "valid_cuts.jsonl.gz").resolve()

    CutSet.from_cuts(train_synth_cuts).to_file(synth_cuts_path)
    CutSet.from_cuts(train_real_cuts).to_file(real_cuts_path)
    CutSet.from_cuts(valid_cuts).to_file(valid_cuts_path)

    mix_cfg = build_mix_config(
        synth_cuts_path=synth_cuts_path,
        synth_count=len(train_synth_cuts),
        real_cuts_path=real_cuts_path,
        real_count=len(train_real_cuts),
        synth_weight=synth_weight,
    )
    mix_out.write_text(json.dumps(mix_cfg, indent=2) + "\n", encoding="utf-8")

    return {
        "out_dir": str(out_dir.resolve()),
        "mix_out": str(mix_out.resolve()),
        "manifests": {
            "train_synth": str(synth_cuts_path),
            "train_real": str(real_cuts_path),
            "valid": str(valid_cuts_path),
        },
        "counts": {
            "train_synth": len(train_synth_cuts),
            "train_real": len(train_real_cuts),
            "valid": len(valid_cuts),
        },
        "mix": mix_cfg,
        "synth_stats": synth_stats,
        "real_stats": real_stats,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.data.build_manifests",
        description="Build validated Lhotse CutSet manifests and mix.json for LLD 1/2.",
    )
    parser.add_argument(
        "--synth-meta",
        type=Path,
        required=True,
        help="Path to synthetic audio metadata JSONL.",
    )
    parser.add_argument(
        "--real-meta",
        type=Path,
        default=None,
        help="Optional path to real-speech tagged audio metadata JSONL.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("tinyasr_work/data/manifests"),
        help="Directory for output *.jsonl.gz manifests (default: tinyasr_work/data/manifests).",
    )
    parser.add_argument(
        "--mix-out",
        type=Path,
        default=Path("tinyasr_work/data/mix.json"),
        help="Output path for mix.json (default: tinyasr_work/data/mix.json).",
    )
    parser.add_argument(
        "--synth-weight",
        type=float,
        default=DEFAULT_SYNTH_WEIGHT,
        help=f"Sampling weight for synthetic data in mix.json (default: {DEFAULT_SYNTH_WEIGHT}).",
    )
    parser.add_argument(
        "--min-duration",
        type=float,
        default=DEFAULT_MIN_DURATION,
        help=f"Minimum utterance duration in seconds (default: {DEFAULT_MIN_DURATION}).",
    )
    parser.add_argument(
        "--max-duration",
        type=float,
        default=DEFAULT_MAX_DURATION,
        help=f"Maximum utterance duration in seconds (default: {DEFAULT_MAX_DURATION}).",
    )
    parser.add_argument(
        "--no-whitespace-check",
        action="store_true",
        help="Disable LLD 01 whitespace boundary checks during tag validation.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        summary = build_manifests(
            synth_meta=args.synth_meta,
            real_meta=args.real_meta,
            out_dir=args.out_dir,
            mix_out=args.mix_out,
            synth_weight=args.synth_weight,
            min_duration=args.min_duration,
            max_duration=args.max_duration,
            check_whitespace=not args.no_whitespace_check,
        )
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
