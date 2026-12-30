"""Per-row symmetric INT8 exporter for minishlab/potion-base-8M (LLD 03 Section 3).

Downloads ``model.safetensors`` and ``tokenizer.json`` directly from HuggingFace
using ``huggingface_hub`` (no ``model2vec`` dependency required), quantizes the
embedding table to symmetric per-row INT8 with float16 scales, saves
``embeddings_int8.npz`` + ``tokenizer.json``, and verifies size <= 8.0 MB and
cosine fidelity.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

DEFAULT_REPO_ID = "minishlab/potion-base-8M"
MAX_BUNDLE_BYTES = 8 * 1024 * 1024  # 8.0 MB (8,388,608 bytes)


def quantize_embeddings_int8(
    emb_fp32: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize a 2D float32 embedding matrix using per-row symmetric INT8.

    Returns ``(emb_int8, scales_fp16)`` with shapes ``[V, D]`` and ``[V, 1]``.
    """
    arr = np.asarray(emb_fp32, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D embedding matrix, got shape {arr.shape}")

    max_abs = np.max(np.abs(arr), axis=1, keepdims=True)
    scales_fp32 = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype(np.float32)
    emb_int8 = np.clip(np.rint(arr / scales_fp32), -127, 127).astype(np.int8)
    scales_fp16 = scales_fp32.astype(np.float16)
    return emb_int8, scales_fp16


def compute_cosine_fidelity(
    emb_fp32: np.ndarray,
    emb_int8: np.ndarray,
    scales_fp16: np.ndarray,
    *,
    sample_size: int = 2048,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute ``(mean_cos, min_cos)`` between FP32 and dequantized INT8 rows."""
    arr = np.asarray(emb_fp32, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1)
    nonzero_idx = np.flatnonzero(norms > 1e-8)
    if len(nonzero_idx) == 0:
        return 1.0, 1.0

    rng = np.random.default_rng(seed)
    n = min(sample_size, len(nonzero_idx))
    chosen = rng.choice(nonzero_idx, size=n, replace=False)

    orig = arr[chosen]
    deq = emb_int8[chosen].astype(np.float32) * scales_fp16[chosen].astype(np.float32)

    orig_norm = np.maximum(np.linalg.norm(orig, axis=1), 1e-8)
    deq_norm = np.maximum(np.linalg.norm(deq, axis=1), 1e-8)
    cos = np.sum(orig * deq, axis=1) / (orig_norm * deq_norm)
    return float(np.mean(cos)), float(np.min(cos))


def _load_embedding_tensor(safetensors_path: Path) -> tuple[str, np.ndarray]:
    from safetensors import safe_open

    with safe_open(str(safetensors_path), framework="numpy", device="cpu") as f:
        keys = list(f.keys())
        if "embeddings" in keys:
            key = "embeddings"
        else:
            candidates = []
            for k in keys:
                arr = f.get_tensor(k)
                if arr.ndim == 2:
                    candidates.append(k)
            if len(candidates) != 1:
                raise ValueError(
                    f"Could not uniquely identify embedding tensor in {safetensors_path}; "
                    f"keys={keys}"
                )
            key = candidates[0]
        return key, np.asarray(f.get_tensor(key), dtype=np.float32)


def export_potion_int8(
    out_dir: str | Path,
    *,
    repo_id: str = DEFAULT_REPO_ID,
    source_dir: str | Path | None = None,
    max_bytes: int = MAX_BUNDLE_BYTES,
    sample_size: int = 2048,
    seed: int = 42,
) -> dict[str, object]:
    """Download/load Potion FP32 weights, quantize to INT8, and save artifact."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if source_dir is not None:
        src_path = Path(source_dir)
        st_path = src_path / "model.safetensors"
        tok_path = src_path / "tokenizer.json"
        if not st_path.is_file() or not tok_path.is_file():
            raise FileNotFoundError(
                f"Expected model.safetensors and tokenizer.json inside {src_path}"
            )
    else:
        from huggingface_hub import hf_hub_download

        st_path = Path(hf_hub_download(repo_id=repo_id, filename="model.safetensors"))
        tok_path = Path(hf_hub_download(repo_id=repo_id, filename="tokenizer.json"))

    tensor_key, emb_fp32 = _load_embedding_tensor(st_path)
    emb_int8, scales_fp16 = quantize_embeddings_int8(emb_fp32)
    mean_cos, min_cos = compute_cosine_fidelity(
        emb_fp32, emb_int8, scales_fp16, sample_size=sample_size, seed=seed
    )

    emb_out = out_path / "embeddings_int8.npz"
    tok_out = out_path / "tokenizer.json"
    np.savez_compressed(str(emb_out), emb_int8=emb_int8, scales=scales_fp16)
    if tok_path.resolve() != tok_out.resolve():
        shutil.copy2(tok_path, tok_out)

    emb_bytes = emb_out.stat().st_size
    tok_bytes = tok_out.stat().st_size
    total_bytes = emb_bytes + tok_bytes
    size_ok = total_bytes <= max_bytes

    summary: dict[str, object] = {
        "out_dir": str(out_path),
        "repo_id": repo_id if source_dir is None else str(source_dir),
        "source_tensor": tensor_key,
        "vocab_size": int(emb_int8.shape[0]),
        "dim": int(emb_int8.shape[1]),
        "embeddings_bytes": emb_bytes,
        "tokenizer_bytes": tok_bytes,
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 3),
        "max_bytes": max_bytes,
        "size_ok": size_ok,
        "mean_cosine_sim": round(mean_cos, 6),
        "min_cosine_sim": round(min_cos, 6),
    }
    if not size_ok:
        raise RuntimeError(
            f"Exported INT8 bundle exceeds size limit: {total_bytes} > {max_bytes} bytes"
        )
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m src.binder.export_potion_int8",
        description="Quantize minishlab/potion-base-8M to per-row symmetric INT8.",
    )
    parser.add_argument(
        "--out-dir",
        default="tinyasr_work/potion_int8",
        help="Output directory for embeddings_int8.npz and tokenizer.json.",
    )
    parser.add_argument(
        "--repo-id",
        default=DEFAULT_REPO_ID,
        help=f"HuggingFace repo ID (default: {DEFAULT_REPO_ID}).",
    )
    parser.add_argument(
        "--source-dir",
        default=None,
        help="Optional local directory containing model.safetensors and tokenizer.json.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        summary = export_potion_int8(
            out_dir=args.out_dir,
            repo_id=args.repo_id,
            source_dir=args.source_dir,
        )
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
