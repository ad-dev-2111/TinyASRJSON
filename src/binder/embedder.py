"""Fast CPU INT8 static embedder backed by numpy + tokenizers (LLD 03)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from tokenizers import Tokenizer


class Int8StaticEmbedder:
    """Mean-pooled, L2-normalized static embedder using per-row INT8 tables."""

    def __init__(self, model_dir: str | Path) -> None:
        model_path = Path(model_dir)
        emb_path = model_path / "embeddings_int8.npz"
        tok_path = model_path / "tokenizer.json"

        if not emb_path.is_file():
            raise FileNotFoundError(f"Missing INT8 embeddings archive: {emb_path}")
        if not tok_path.is_file():
            raise FileNotFoundError(f"Missing tokenizer file: {tok_path}")

        with np.load(str(emb_path)) as data:
            if "emb_int8" not in data or "scales" not in data:
                raise KeyError(
                    f"{emb_path} must contain 'emb_int8' and 'scales' arrays"
                )
            emb_int8 = np.asarray(data["emb_int8"], dtype=np.int8)
            scales = np.asarray(data["scales"], dtype=np.float32)

        if emb_int8.ndim != 2:
            raise ValueError(f"Expected 2D emb_int8 array, got shape {emb_int8.shape}")
        if scales.ndim == 1:
            scales = scales[:, None]
        if scales.shape != (emb_int8.shape[0], 1):
            raise ValueError(
                f"Expected scales shape ({emb_int8.shape[0]}, 1), got {scales.shape}"
            )

        self._emb_int8 = np.ascontiguousarray(emb_int8)
        self._scales = np.ascontiguousarray(scales)
        raw_tok = Tokenizer.from_file(str(tok_path))
        self._tokenizer: Any = raw_tok.compile() if hasattr(raw_tok, "compile") else raw_tok

    @property
    def dim(self) -> int:
        return int(self._emb_int8.shape[1])

    @property
    def vocab_size(self) -> int:
        return int(self._emb_int8.shape[0])

    def encode_ids(self, ids: list[int]) -> np.ndarray:
        """Mean-pool dequantized token rows for ``ids`` and L2-normalize."""
        if not ids:
            return np.zeros((self.dim,), dtype=np.float32)

        vocab = self.vocab_size
        valid = [i for i in ids if 0 <= i < vocab]
        if not valid:
            return np.zeros((self.dim,), dtype=np.float32)

        idx = np.asarray(valid, dtype=np.int64)
        rows = self._emb_int8[idx].astype(np.float32) * self._scales[idx]
        vec = rows.mean(axis=0, dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        vec /= max(norm, 1e-8)
        return vec

    def encode_one(self, text: str) -> np.ndarray:
        """Encode a single string to a float32 L2-normalized vector of shape ``[D]``."""
        if not text or not text.strip():
            return np.zeros((self.dim,), dtype=np.float32)
        enc = self._tokenizer.encode(text)
        return self.encode_ids(enc.ids)

    def encode(self, texts: list[str]) -> np.ndarray:
        """Batch-encode strings to a float32 L2-normalized matrix ``[len(texts), D]``."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        non_empty_indices: list[int] = []
        non_empty_texts: list[str] = []
        for idx, text in enumerate(texts):
            if text and text.strip():
                non_empty_indices.append(idx)
                non_empty_texts.append(text)

        if non_empty_texts:
            encodings = self._tokenizer.encode_batch(non_empty_texts)
            for out_idx, enc in zip(non_empty_indices, encodings):
                out[out_idx] = self.encode_ids(enc.ids)
        return out
