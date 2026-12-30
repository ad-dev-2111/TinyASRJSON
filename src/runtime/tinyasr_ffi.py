"""Python ctypes wrapper for Apache-2.0 dkaraush/tinyasr C API (LLD 04).

Matches ``include/tinyasr.h`` (library API version 10) from
https://github.com/dkaraush/tinyasr (Apache-2.0). Never uses the GPL-3.0
``tinyasr`` crate from crates.io.

Key upstream C-API requirements verified against ``include/tinyasr.h`` and
``src/ffi.rs``:
- ``tinyasr_load`` / ``tinyasr_load_file`` require BOTH a recognizer model
  (``.tzf``, uncompressed INT4) AND Silero VAD (``silero_vad.onnx`` v5/v6).
  This wrapper transparently decompresses ``.tzf.gz`` and ``.onnx.gz`` inputs
  in memory when needed.
- ``tinyasr_session_new`` and ``tinyasr_file_new`` require EXACTLY ONE language
  code (e.g. ``"en"``). Empty string or comma-separated lists return NULL.
- Audio input must be 1D contiguous 16 kHz mono ``float32`` PCM in ``[-1, 1]``.
- Returned JSON strings are owned by the C object and valid only until the next
  call on that object; this wrapper copies/decodes them immediately.
"""

from __future__ import annotations

import ctypes
import gzip
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from types import TracebackType
from typing import Any, Protocol, Self, runtime_checkable

import numpy as np

DEFAULT_LIB_PATH = (
    Path(__file__).resolve().parents[2]
    / "tinyasr_work"
    / "tinyasr_native"
    / "build"
    / "libtinyasr.so"
)

DEFAULT_VAD_CANDIDATES = (
    Path(__file__).resolve().parents[2]
    / "tinyasr_work"
    / "tinyasr_native"
    / "models"
    / "silero_vad.onnx",
    Path(__file__).resolve().parents[2]
    / "tinyasr_work"
    / "tinyasr_native"
    / "models"
    / "silero_vad.onnx.gz",
)

EXPECTED_C_API_VERSION = 10
_ERR_BUF_SIZE = 512


@runtime_checkable
class ASRBackend(Protocol):
    """Protocol implemented by native and mock ASR backends."""

    def transcribe(self, audio_pcm_16k: np.ndarray) -> str:
        """Transcribe 1D 16 kHz mono float32 PCM audio into an inline-tagged string."""
        ...


class MockASRBackend:
    """Deterministic mock ASR backend for testing without a trained .tzf model."""

    def __init__(
        self,
        response: str | Sequence[str] | Callable[[np.ndarray], str] = "",
    ) -> None:
        self._response = response
        self.calls: int = 0
        self.chunk_lengths: list[int] = []

    def transcribe(self, audio_pcm_16k: np.ndarray) -> str:
        arr = np.asarray(audio_pcm_16k)
        self.chunk_lengths.append(int(arr.shape[0]))
        idx = self.calls
        self.calls += 1

        if callable(self._response):
            return str(self._response(arr))
        if isinstance(self._response, str):
            return self._response
        if not self._response:
            return ""
        return str(self._response[min(idx, len(self._response) - 1)])


def _configure_c_signatures(lib: ctypes.CDLL) -> None:
    """Bind exact ctypes argtypes/restypes matching include/tinyasr.h (v10)."""
    c_void_p = ctypes.c_void_p
    c_char_p = ctypes.c_char_p
    c_uint8_p = ctypes.POINTER(ctypes.c_uint8)
    c_float_p = ctypes.POINTER(ctypes.c_float)

    lib.tinyasr_version.argtypes = []
    lib.tinyasr_version.restype = ctypes.c_uint32

    lib.tinyasr_load.argtypes = [
        c_uint8_p,
        ctypes.c_size_t,
        c_uint8_p,
        ctypes.c_size_t,
        c_char_p,
        ctypes.c_size_t,
    ]
    lib.tinyasr_load.restype = c_void_p

    if hasattr(lib, "tinyasr_load_file"):
        lib.tinyasr_load_file.argtypes = [c_char_p, c_char_p, c_char_p, ctypes.c_size_t]
        lib.tinyasr_load_file.restype = c_void_p

    lib.tinyasr_set_para.argtypes = [
        c_void_p,
        c_uint8_p,
        ctypes.c_size_t,
        c_char_p,
        ctypes.c_size_t,
    ]
    lib.tinyasr_set_para.restype = ctypes.c_int

    if hasattr(lib, "tinyasr_set_para_file"):
        lib.tinyasr_set_para_file.argtypes = [c_void_p, c_char_p, c_char_p, ctypes.c_size_t]
        lib.tinyasr_set_para_file.restype = ctypes.c_int

    lib.tinyasr_free.argtypes = [c_void_p]
    lib.tinyasr_free.restype = None

    lib.tinyasr_chunk_ms.argtypes = [c_void_p]
    lib.tinyasr_chunk_ms.restype = ctypes.c_uint32

    lib.tinyasr_lang_count.argtypes = [c_void_p]
    lib.tinyasr_lang_count.restype = ctypes.c_uint32

    lib.tinyasr_lang.argtypes = [c_void_p, ctypes.c_uint32]
    lib.tinyasr_lang.restype = c_char_p

    lib.tinyasr_set_threads.argtypes = [c_void_p, ctypes.c_uint32]
    lib.tinyasr_set_threads.restype = None

    lib.tinyasr_session_new.argtypes = [
        c_void_p,
        c_char_p,
        c_void_p,
        ctypes.c_uint32,
        ctypes.c_int,
        c_char_p,
        ctypes.c_size_t,
    ]
    lib.tinyasr_session_new.restype = c_void_p

    lib.tinyasr_session_push.argtypes = [c_void_p, c_float_p, ctypes.c_size_t]
    lib.tinyasr_session_push.restype = c_char_p

    lib.tinyasr_session_finish.argtypes = [c_void_p]
    lib.tinyasr_session_finish.restype = c_char_p

    lib.tinyasr_session_lang.argtypes = [c_void_p]
    lib.tinyasr_session_lang.restype = c_char_p

    lib.tinyasr_session_set_context.argtypes = [
        c_void_p,
        c_char_p,
        c_char_p,
        c_char_p,
        ctypes.c_float,
    ]
    lib.tinyasr_session_set_context.restype = None

    lib.tinyasr_session_free.argtypes = [c_void_p]
    lib.tinyasr_session_free.restype = None

    lib.tinyasr_file_new.argtypes = [
        c_void_p,
        c_char_p,
        ctypes.c_uint32,
        c_char_p,
        ctypes.c_size_t,
    ]
    lib.tinyasr_file_new.restype = c_void_p

    lib.tinyasr_file_set_context.argtypes = [
        c_void_p,
        c_char_p,
        c_char_p,
        c_char_p,
        ctypes.c_float,
    ]
    lib.tinyasr_file_set_context.restype = None

    lib.tinyasr_file_push.argtypes = [c_void_p, c_float_p, ctypes.c_size_t]
    lib.tinyasr_file_push.restype = None

    lib.tinyasr_file_finish.argtypes = [c_void_p]
    lib.tinyasr_file_finish.restype = None

    lib.tinyasr_file_lang.argtypes = [c_void_p]
    lib.tinyasr_file_lang.restype = c_char_p

    lib.tinyasr_file_next.argtypes = [c_void_p]
    lib.tinyasr_file_next.restype = c_char_p

    lib.tinyasr_file_progress.argtypes = [c_void_p]
    lib.tinyasr_file_progress.restype = ctypes.c_float

    lib.tinyasr_file_position.argtypes = [c_void_p]
    lib.tinyasr_file_position.restype = ctypes.c_float

    lib.tinyasr_file_free.argtypes = [c_void_p]
    lib.tinyasr_file_free.restype = None


def load_tinyasr_library(lib_path: str | Path | None = None) -> ctypes.CDLL:
    """Load ``libtinyasr.so`` and configure C-API ctypes signatures."""
    resolved = Path(lib_path) if lib_path is not None else DEFAULT_LIB_PATH
    if not resolved.is_file():
        raise FileNotFoundError(
            f"tinyasr shared library not found at {resolved}. "
            "Build it with scripts/build_tinyasr_native.sh."
        )
    try:
        lib = ctypes.CDLL(str(resolved))
    except OSError as exc:
        raise RuntimeError(f"Failed to load tinyasr library {resolved}: {exc}") from exc
    _configure_c_signatures(lib)
    return lib


def probe_library_version(lib_path: str | Path | None = None) -> int:
    """Load ``libtinyasr.so`` and return ``tinyasr_version()``."""
    lib = load_tinyasr_library(lib_path)
    return int(lib.tinyasr_version())


def _read_maybe_gzip(path: Path) -> bytes:
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as fh:
            return fh.read()
    return path.read_bytes()


def _resolve_vad_path(model_path: Path, vad_path: str | Path | None) -> Path:
    if vad_path is not None:
        p = Path(vad_path)
        if not p.is_file():
            raise FileNotFoundError(f"Silero VAD model file not found: {p}")
        return p

    sibling_candidates = (
        model_path.parent / "silero_vad.onnx",
        model_path.parent / "silero_vad.onnx.gz",
    )
    for candidate in (*sibling_candidates, *DEFAULT_VAD_CANDIDATES):
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        "Silero VAD ONNX model (silero_vad.onnx or silero_vad.onnx.gz) not found. "
        "Pass vad_path explicitly or place it next to the .tzf model."
    )


def _join_words(words: Sequence[dict[str, Any]]) -> str:
    """Join tinyasr word objects respecting ``join: true`` (no leading space)."""
    parts: list[str] = []
    for w in words:
        text = str(w.get("text", ""))
        if not text:
            continue
        if parts and not bool(w.get("join", False)):
            parts.append(" ")
        parts.append(text)
    return "".join(parts)


def _decode_err(buf: ctypes.Array[ctypes.c_char]) -> str:
    return buf.value.decode("utf-8", errors="replace").strip() or "unknown error"


class TinyASRFFI:
    """Safe Python wrapper around Apache-2.0 ``dkaraush/tinyasr`` C-API (v10)."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        lib_path: str | Path | None = None,
        vad_path: str | Path | None = None,
        lang: str = "en",
        beam: int = 0,
        num_threads: int = 1,
    ) -> None:
        self._models: ctypes.c_void_p | None = None
        self._lib: ctypes.CDLL | None = None

        model_p = Path(model_path)
        if not model_p.is_file():
            raise FileNotFoundError(f"TinyASR model file not found: {model_p}")

        vad_p = _resolve_vad_path(model_p, vad_path)
        lib = load_tinyasr_library(lib_path)

        api_version = int(lib.tinyasr_version())
        if api_version != EXPECTED_C_API_VERSION:
            raise RuntimeError(
                f"Unsupported tinyasr C-API version {api_version}; "
                f"expected {EXPECTED_C_API_VERSION}."
            )

        err_buf = ctypes.create_string_buffer(_ERR_BUF_SIZE)

        if (
            model_p.suffix != ".gz"
            and vad_p.suffix != ".gz"
            and hasattr(lib, "tinyasr_load_file")
        ):
            ptr = lib.tinyasr_load_file(
                str(model_p).encode("utf-8"),
                str(vad_p).encode("utf-8"),
                err_buf,
                len(err_buf),
            )
        else:
            asr_bytes = _read_maybe_gzip(model_p)
            vad_bytes = _read_maybe_gzip(vad_p)
            if not asr_bytes:
                raise RuntimeError(f"TinyASR model file is empty: {model_p}")
            if not vad_bytes:
                raise RuntimeError(f"Silero VAD file is empty: {vad_p}")
            asr_buf = (ctypes.c_uint8 * len(asr_bytes)).from_buffer_copy(asr_bytes)
            vad_buf = (ctypes.c_uint8 * len(vad_bytes)).from_buffer_copy(vad_bytes)
            ptr = lib.tinyasr_load(
                asr_buf,
                len(asr_bytes),
                vad_buf,
                len(vad_bytes),
                err_buf,
                len(err_buf),
            )

        if not ptr:
            raise RuntimeError(f"tinyasr_load failed: {_decode_err(err_buf)}")

        self._lib = lib
        self._models = ctypes.c_void_p(ptr)
        self.model_path = model_p
        self.vad_path = vad_p
        self.lang = lang
        self.beam = int(beam)
        self.api_version = api_version

        if num_threads and num_threads > 1:
            self.set_threads(num_threads)

    def _ensure_open(self) -> tuple[ctypes.CDLL, ctypes.c_void_p]:
        if self._lib is None or not self._models:
            raise RuntimeError("TinyASRFFI instance is closed.")
        return self._lib, self._models

    def version(self) -> int:
        lib, _ = self._ensure_open()
        return int(lib.tinyasr_version())

    def chunk_ms(self) -> int:
        lib, models = self._ensure_open()
        return int(lib.tinyasr_chunk_ms(models))

    def languages(self) -> list[str]:
        lib, models = self._ensure_open()
        count = int(lib.tinyasr_lang_count(models))
        langs: list[str] = []
        for idx in range(count):
            raw = lib.tinyasr_lang(models, idx)
            if raw:
                langs.append(raw.decode("utf-8", errors="replace"))
        return langs

    def set_threads(self, num_threads: int) -> None:
        lib, models = self._ensure_open()
        lib.tinyasr_set_threads(models, max(1, int(num_threads)))

    def transcribe_words(
        self,
        audio_pcm_16k: np.ndarray,
        *,
        lang: str | None = None,
        beam: int | None = None,
        context: tuple[str | None, str | None, str | None, float] | None = None,
    ) -> list[dict[str, Any]]:
        """Run offline file transcription via ``tinyasr_file_*`` and return word dicts."""
        lib, models = self._ensure_open()
        pcm = np.ascontiguousarray(audio_pcm_16k, dtype=np.float32)
        if pcm.ndim != 1:
            raise ValueError(f"Expected 1D mono float32 PCM, got shape {pcm.shape}")
        if pcm.size == 0:
            return []

        use_lang = self.lang if lang is None else lang
        if not use_lang:
            raise ValueError("tinyasr requires exactly one non-empty language code.")
        use_beam = self.beam if beam is None else int(beam)

        err_buf = ctypes.create_string_buffer(_ERR_BUF_SIZE)
        file_handle = lib.tinyasr_file_new(
            models,
            use_lang.encode("utf-8"),
            max(0, use_beam),
            err_buf,
            len(err_buf),
        )
        if not file_handle:
            raise RuntimeError(f"tinyasr_file_new failed: {_decode_err(err_buf)}")

        f_ptr = ctypes.c_void_p(file_handle)
        words: list[dict[str, Any]] = []
        try:
            if context is not None:
                title, description, caption, score = context
                lib.tinyasr_file_set_context(
                    f_ptr,
                    title.encode("utf-8") if title else None,
                    description.encode("utf-8") if description else None,
                    caption.encode("utf-8") if caption else None,
                    ctypes.c_float(float(score)),
                )

            pcm_ptr = pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            lib.tinyasr_file_push(f_ptr, pcm_ptr, pcm.size)
            while True:
                raw = lib.tinyasr_file_next(f_ptr)
                if not raw:
                    break
                words.extend(json.loads(raw.decode("utf-8")))

            lib.tinyasr_file_finish(f_ptr)
            while True:
                raw = lib.tinyasr_file_next(f_ptr)
                if not raw:
                    break
                words.extend(json.loads(raw.decode("utf-8")))
        finally:
            lib.tinyasr_file_free(f_ptr)

        return words

    def transcribe(
        self,
        audio_pcm_16k: np.ndarray,
        *,
        lang: str | None = None,
        beam: int | None = None,
        context: tuple[str | None, str | None, str | None, float] | None = None,
    ) -> str:
        """Transcribe 1D 16 kHz mono float32 PCM into text."""
        words = self.transcribe_words(audio_pcm_16k, lang=lang, beam=beam, context=context)
        return _join_words(words)

    def close(self) -> None:
        lib = getattr(self, "_lib", None)
        models = getattr(self, "_models", None)
        if lib is not None and models:
            try:
                lib.tinyasr_free(models)
            finally:
                self._models = None
                self._lib = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
