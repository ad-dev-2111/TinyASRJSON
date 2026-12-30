#!/usr/bin/env python3
"""Average top-K float32 TinyASR checkpoints (.pt or .safetensors) into averaged.safetensors.

Supports either:
- Explicit checkpoint list: --checkpoints ckpt1 ckpt2 ... --output out.safetensors
- Auto-selection by lowest validation loss: --exp-dir exp/tinyasr_ner_fp32 --top-k 5 [--metrics-log path]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def _load_state_and_meta(path: Path) -> tuple[dict[str, Any], dict[str, str]]:
    """Load tensor state dict (and safetensors metadata if available) on CPU."""
    import torch

    if path.suffix == ".safetensors":
        from safetensors import safe_open

        state: dict[str, Any] = {}
        with safe_open(str(path), framework="pt", device="cpu") as f:
            meta = dict(f.metadata() or {})
            for key in f.keys():  # noqa: SIM118 - safetensors safe_open is not iterable
                state[key] = f.get_tensor(key)
        return state, meta

    ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict):
        raise TypeError(f"Unsupported checkpoint object type in {path}: {type(ckpt).__name__}")
    state = ckpt.get("model", ckpt)
    if not isinstance(state, dict) or not state:
        raise ValueError(f"{path} does not contain a non-empty tensor state dict")
    return state, {}


def _extract_loss_records(metrics_path: Path, exp_dir: Path) -> list[tuple[float, Path]]:
    """Parse validation loss records from JSON or JSONL into (valid_loss, ckpt_path)."""
    raw = metrics_path.read_text(encoding="utf-8").strip()
    if not raw:
        raise ValueError(f"Metrics log is empty: {metrics_path}")

    entries: list[dict[str, Any]] = []
    if metrics_path.suffix == ".jsonl":
        for line in raw.splitlines():
            if line.strip():
                entries.append(json.loads(line))
    else:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            entries = [e for e in parsed if isinstance(e, dict)]
        elif isinstance(parsed, dict):
            # Support {"checkpoint-1000.pt": 0.42} or {"1000": {"valid_loss": 0.42}} or {"entries": [...]}
            if "entries" in parsed and isinstance(parsed["entries"], list):
                entries = [e for e in parsed["entries"] if isinstance(e, dict)]
            elif "checkpoints" in parsed and isinstance(parsed["checkpoints"], list):
                entries = [e for e in parsed["checkpoints"] if isinstance(e, dict)]
            else:
                for k, v in parsed.items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        entries.append({"checkpoint": k, "valid_loss": float(v)})
                    elif isinstance(v, dict):
                        row = dict(v)
                        row.setdefault("checkpoint", k)
                        entries.append(row)
        else:
            raise ValueError(f"Unsupported JSON metrics format in {metrics_path}")

    results: list[tuple[float, Path]] = []
    for row in entries:
        loss = None
        for loss_key in ("valid_loss", "val_loss", "dev_loss", "loss"):
            if loss_key in row and isinstance(row[loss_key], (int, float)) and not isinstance(row[loss_key], bool):
                loss = float(row[loss_key])
                break
        if loss is None:
            continue

        ckpt_path: Path | None = None
        for path_key in ("path", "checkpoint", "ckpt"):
            val = row.get(path_key)
            if isinstance(val, str) and val.strip():
                cand = Path(val)
                if not cand.is_absolute():
                    cand = exp_dir / cand
                if cand.is_file():
                    ckpt_path = cand
                    break
        if ckpt_path is None and "step" in row:
            step = row["step"]
            for suffix in (".safetensors", ".pt"):
                cand = exp_dir / f"checkpoint-{step}{suffix}"
                if cand.is_file():
                    ckpt_path = cand
                    break
        if ckpt_path is not None:
            results.append((loss, ckpt_path))

    if not results:
        raise ValueError(f"No matching checkpoints with validation loss found in {metrics_path}")
    results.sort(key=lambda item: (item[0], str(item[1])))
    return results


def _discover_latest_checkpoints(exp_dir: Path, top_k: int) -> list[Path]:
    """Fallback when no metrics log is provided: pick the last top_k checkpoint-<step>.(pt|safetensors)."""
    pattern = re.compile(r"^checkpoint-(\d+)\.(pt|safetensors)$")
    found: list[tuple[int, Path]] = []
    for path in exp_dir.iterdir():
        if not path.is_file():
            continue
        match = pattern.match(path.name)
        if match:
            found.append((int(match.group(1)), path))
    if not found:
        raise FileNotFoundError(f"No checkpoint-<step>.(pt|safetensors) files found in {exp_dir}")
    found.sort(key=lambda item: item[0], reverse=True)
    return [p for _, p in found[:top_k]]


def select_checkpoints(
    checkpoints: list[Path] | None,
    exp_dir: Path | None,
    top_k: int,
    metrics_log: Path | None,
) -> tuple[list[Path], list[float] | None]:
    """Resolve the list of checkpoints to average."""
    if top_k < 1:
        raise ValueError("--top-k must be >= 1")

    if checkpoints:
        resolved = [p.resolve() for p in checkpoints]
        for p in resolved:
            if not p.is_file():
                raise FileNotFoundError(f"Checkpoint not found: {p}")
        return resolved, None

    if exp_dir is None:
        raise ValueError("Specify either --checkpoints or --exp-dir")
    exp_dir = exp_dir.resolve()
    if not exp_dir.is_dir():
        raise FileNotFoundError(f"Experiment directory not found: {exp_dir}")

    candidate_log = metrics_log
    if candidate_log is None:
        for default_name in ("metrics.json", "metrics.jsonl", "valid_losses.json"):
            p = exp_dir / default_name
            if p.is_file():
                candidate_log = p
                break

    if candidate_log is not None:
        scored = _extract_loss_records(candidate_log.resolve(), exp_dir)[:top_k]
        return [p.resolve() for _, p in scored], [loss for loss, _ in scored]

    return [p.resolve() for p in _discover_latest_checkpoints(exp_dir, top_k)], None


def average_checkpoints(
    checkpoint_paths: list[Path],
    output_path: Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Average checkpoints in float64 precision and save float32 .safetensors."""
    import torch
    from safetensors.torch import save_file

    if not checkpoint_paths:
        raise ValueError("No checkpoints provided to average")
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing output: {output_path} (pass --overwrite)")

    accum: dict[str, torch.Tensor] | None = None
    base_meta: dict[str, str] = {}
    ref_keys: set[str] | None = None

    for path in checkpoint_paths:
        state, meta = _load_state_and_meta(path)
        if not state or any(not torch.is_tensor(v) for v in state.values()):
            raise ValueError(f"{path} is not a valid tensor state dict")
        if accum is None:
            ref_keys = set(state.keys())
            base_meta = dict(meta)
            accum = {
                k: v.to(dtype=torch.float64).clone() if v.is_floating_point() else v.clone()
                for k, v in state.items()
            }
        else:
            if set(state.keys()) != ref_keys:
                raise ValueError(f"Tensor keys differ in {path}")
            for k, v in state.items():
                if tuple(accum[k].shape) != tuple(v.shape):
                    raise ValueError(f"Shape mismatch for {k} in {path}: {tuple(accum[k].shape)} vs {tuple(v.shape)}")
                if v.is_floating_point():
                    accum[k].add_(v.to(dtype=torch.float64))
                elif not torch.equal(accum[k], v):
                    raise ValueError(f"Non-floating buffer differs for {k} in {path}")

    assert accum is not None
    n = float(len(checkpoint_paths))
    out_state: dict[str, torch.Tensor] = {}
    for k, v in accum.items():
        if v.is_floating_point():
            avg = (v / n).to(dtype=torch.float32).contiguous()
            if not torch.isfinite(avg).all():
                raise ValueError(f"Non-finite values after averaging tensor {k}")
            out_state[k] = avg
        else:
            out_state[k] = v.contiguous()

    base_meta["precision"] = "float32"
    base_meta["format"] = "pt"
    base_meta["averaged_count"] = str(len(checkpoint_paths))
    base_meta["averaged_from"] = ",".join(p.name for p in checkpoint_paths)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(out_state, str(output_path), metadata=base_meta)

    return {
        "output": str(output_path.resolve()),
        "count": len(checkpoint_paths),
        "checkpoints": [str(p) for p in checkpoint_paths],
        "num_tensors": len(out_state),
        "metadata": base_meta,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="+", type=Path, help="Explicit checkpoint paths (.pt or .safetensors)")
    parser.add_argument("--exp-dir", type=Path, help="Experiment directory for auto-selecting checkpoints")
    parser.add_argument("--metrics-log", type=Path, help="Optional JSON/JSONL metrics log with validation loss")
    parser.add_argument("--top-k", type=int, default=5, help="Number of checkpoints to average (default: 5)")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("exp/tinyasr_ner_fp32/averaged.safetensors"),
        help="Output .safetensors path",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output if it exists")
    args = parser.parse_args(argv)

    selected, losses = select_checkpoints(
        checkpoints=args.checkpoints,
        exp_dir=args.exp_dir,
        top_k=args.top_k,
        metrics_log=args.metrics_log,
    )
    report = average_checkpoints(selected, args.output, overwrite=args.overwrite)
    if losses is not None:
        report["selected_valid_losses"] = losses
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
