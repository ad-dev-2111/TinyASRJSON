"""LLD 04 end-to-end runtime integration, packaging, and evaluation package."""

from __future__ import annotations

from src.runtime.audio import (
    DEFAULT_MAX_CHUNK_SEC,
    TARGET_SAMPLE_RATE,
    chunk_audio_vad,
    preprocess_audio,
)
from src.runtime.engine import VoiceToJsonEngine
from src.runtime.tinyasr_ffi import (
    EXPECTED_C_API_VERSION,
    ASRBackend,
    MockASRBackend,
    TinyASRFFI,
    load_tinyasr_library,
    probe_library_version,
)

__all__ = [
    "DEFAULT_MAX_CHUNK_SEC",
    "EXPECTED_C_API_VERSION",
    "TARGET_SAMPLE_RATE",
    "ASRBackend",
    "MockASRBackend",
    "TinyASRFFI",
    "VoiceToJsonEngine",
    "chunk_audio_vad",
    "load_tinyasr_library",
    "preprocess_audio",
    "probe_library_version",
]
