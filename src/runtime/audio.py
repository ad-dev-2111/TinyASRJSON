"""Audio preprocessing and energy-based VAD chunking (LLD 04).

Prepares arbitrary waveforms for TinyASR (mono, 16 kHz, contiguous float32)
and splits long recordings (> 30 s) on lowest-energy silence boundaries.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import resample_poly

TARGET_SAMPLE_RATE = 16000
DEFAULT_MAX_CHUNK_SEC = 30.0


def _to_float32_normalized(audio: np.ndarray) -> np.ndarray:
    """Convert integer PCM or float waveforms to float32 in roughly [-1, 1]."""
    arr = np.asarray(audio)
    if arr.dtype == np.float32:
        return arr
    if np.issubdtype(arr.dtype, np.floating):
        return arr.astype(np.float32)
    if arr.dtype == np.int16:
        return arr.astype(np.float32) / np.float32(32768.0)
    if arr.dtype == np.int32:
        return arr.astype(np.float32) / np.float32(2147483648.0)
    if arr.dtype == np.int8:
        return arr.astype(np.float32) / np.float32(128.0)
    if arr.dtype == np.uint8:
        return (arr.astype(np.float32) - np.float32(128.0)) / np.float32(128.0)
    if np.issubdtype(arr.dtype, np.signedinteger):
        info = np.iinfo(arr.dtype)
        scale = float(max(abs(info.min), info.max))
        return arr.astype(np.float32) / np.float32(scale)
    if np.issubdtype(arr.dtype, np.unsignedinteger):
        info = np.iinfo(arr.dtype)
        mid = float(info.max + 1) / 2.0
        return (arr.astype(np.float32) - np.float32(mid)) / np.float32(mid)
    raise TypeError(f"Unsupported audio dtype: {arr.dtype}")


def _downmix_to_mono(audio: np.ndarray) -> np.ndarray:
    """Downmix 1D or 2D audio arrays to a 1D float32 mono waveform."""
    if audio.ndim == 1:
        return audio
    if audio.ndim == 2:
        if audio.shape[0] == 0 or audio.shape[1] == 0:
            return np.zeros(0, dtype=np.float32)
        # Support both (samples, channels) [soundfile/scipy] and
        # (channels, samples) [torchaudio/lhotse] when unambiguously shaped.
        if audio.shape[0] <= 8 and audio.shape[1] > 32:
            return audio.mean(axis=0, dtype=np.float32)
        return audio.mean(axis=-1, dtype=np.float32)
    raise ValueError(f"Expected 1D or 2D audio array, got shape {audio.shape}")


def preprocess_audio(audio: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """Convert arbitrary audio input to 16 kHz mono float32 PCM.

    Steps:
    1. Normalize integer PCM (`int16`/`int32`/`int8`/`uint8`) to `[-1.0, 1.0]`
       and cast floating inputs to `float32`.
    2. Downmix stereo/multi-channel inputs to mono by averaging channels.
    3. Resample non-16 kHz audio to exact `16,000 Hz` via
       `scipy.signal.resample_poly`.
    """
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")

    arr = _to_float32_normalized(audio)
    mono = _downmix_to_mono(arr)

    if mono.size == 0:
        return np.zeros(0, dtype=np.float32)

    if sample_rate != TARGET_SAMPLE_RATE:
        divisor = math.gcd(TARGET_SAMPLE_RATE, int(sample_rate))
        up = TARGET_SAMPLE_RATE // divisor
        down = int(sample_rate) // divisor
        mono = resample_poly(mono, up, down).astype(np.float32, copy=False)

    return np.ascontiguousarray(mono, dtype=np.float32)


def _find_lowest_energy_split(
    audio: np.ndarray,
    search_start: int,
    search_end: int,
    frame_len: int,
) -> int:
    """Find a split index in (search_start, search_end] at lowest RMS energy."""
    region = audio[search_start:search_end]
    n_frames = region.size // frame_len
    if n_frames <= 0:
        return search_end

    # Trim tail for framing only; search covers up to search_end.
    framed = region[: n_frames * frame_len].reshape(n_frames, frame_len)
    energies = np.mean(framed.astype(np.float64) ** 2, axis=1)

    min_energy = float(np.min(energies))
    if min_energy == 0.0:
        # Digital silence: split at the midpoint of the longest contiguous zero run,
        # breaking ties toward the end to keep chunks full.
        zero_indices = np.flatnonzero(energies == 0.0)
        best_start = int(zero_indices[0])
        best_len = 1
        cur_start = int(zero_indices[0])
        cur_len = 1
        for idx in zero_indices[1:]:
            idx_i = int(idx)
            if idx_i == cur_start + cur_len:
                cur_len += 1
            else:
                if cur_len >= best_len:
                    best_start, best_len = cur_start, cur_len
                cur_start, cur_len = idx_i, 1
        if cur_len >= best_len:
            best_start, best_len = cur_start, cur_len
        best_frame = best_start + best_len // 2
    else:
        # Pick the minimum-energy frame; break ties toward later frames.
        min_candidates = np.flatnonzero(energies <= min_energy * (1.0 + 1e-12))
        best_frame = int(min_candidates[-1])

    split_idx = search_start + best_frame * frame_len + frame_len // 2
    if split_idx <= search_start:
        split_idx = min(search_end, search_start + frame_len)
    split_idx = min(split_idx, search_end)
    return split_idx


def chunk_audio_vad(
    audio_16k: np.ndarray,
    max_chunk_sec: float = DEFAULT_MAX_CHUNK_SEC,
    sample_rate: int = TARGET_SAMPLE_RATE,
    *,
    frame_ms: float = 20.0,
    lookback_sec: float = 5.0,
) -> list[np.ndarray]:
    """Split 1D PCM audio into chunks of at most ``max_chunk_sec`` seconds.

    If the waveform duration is less than or equal to ``max_chunk_sec``, returns
    ``[audio_16k]``. Otherwise, greedily cuts near ``max_chunk_sec`` at the
    lowest-energy frame (energy-based VAD silence boundary) inside a lookback
    window ending at ``max_chunk_sec``, guaranteeing every chunk fits within
    ``max_chunk_sec`` and preserving all samples in order.
    """
    if max_chunk_sec <= 0:
        raise ValueError(f"max_chunk_sec must be positive, got {max_chunk_sec}")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if frame_ms <= 0:
        raise ValueError(f"frame_ms must be positive, got {frame_ms}")

    arr = np.asarray(audio_16k)
    if arr.ndim != 1:
        raise ValueError(f"chunk_audio_vad expects 1D mono audio, got shape {arr.shape}")

    max_samples = round(max_chunk_sec * sample_rate)
    if max_samples <= 0:
        raise ValueError("max_chunk_sec * sample_rate must be >= 1 sample")

    total_samples = arr.shape[0]
    if total_samples <= max_samples:
        return [arr]

    frame_len = max(1, round(frame_ms * 1e-3 * sample_rate))
    lookback_samples = min(
        round(max(lookback_sec, 0.0) * sample_rate),
        max(1, round(max_samples * 0.3)),
    )

    chunks: list[np.ndarray] = []
    start = 0
    while total_samples - start > max_samples:
        search_end = start + max_samples
        search_start = max(start + 1, search_end - lookback_samples)
        split_idx = _find_lowest_energy_split(arr, search_start, search_end, frame_len)
        if split_idx <= start:
            split_idx = search_end
        chunks.append(np.ascontiguousarray(arr[start:split_idx]))
        start = split_idx

    if start < total_samples:
        chunks.append(np.ascontiguousarray(arr[start:]))

    return chunks
