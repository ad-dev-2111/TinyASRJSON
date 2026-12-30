"""End-to-end Voice-to-JSON runtime engine (LLD 04).

Wires audio preprocessing & energy-VAD chunking, an ``ASRBackend``
(``TinyASRFFI`` by default, or an injected mock backend), the LLD 03
``VoiceSchemaExtractor``, and ``jsonschema`` validation into a single call.
"""

from __future__ import annotations

import time
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import jsonschema
import numpy as np

from src.runtime.audio import (
    DEFAULT_MAX_CHUNK_SEC,
    TARGET_SAMPLE_RATE,
    chunk_audio_vad,
    preprocess_audio,
)
from src.runtime.tinyasr_ffi import ASRBackend, TinyASRFFI

VALIDATION_MODE = "strict_optional_null_omitted"


def _schema_allows_null(prop_schema: Any) -> bool:
    """Return True if a JSON Schema fragment explicitly accepts ``null``."""
    if not isinstance(prop_schema, dict):
        return True
    schema_type = prop_schema.get("type")
    if schema_type == "null":
        return True
    if isinstance(schema_type, list) and "null" in schema_type:
        return True
    if "enum" in prop_schema and None in prop_schema["enum"]:
        return True
    for kw in ("anyOf", "oneOf"):
        branches = prop_schema.get(kw)
        if isinstance(branches, list) and any(_schema_allows_null(b) for b in branches):
            return True
    return False


def _strip_optional_nulls(data: Any, schema: dict[str, Any]) -> Any:
    """Return a validation copy omitting ``None`` values for non-required fields.

    Required fields that are ``None`` are preserved so strict validation rejects
    them. Fields whose schema explicitly permits ``null`` are also preserved.
    """
    if not isinstance(data, dict) or not isinstance(schema, dict):
        return data

    required = set(schema.get("required") or [])
    properties = schema.get("properties") or {}
    out: dict[str, Any] = {}

    for key, value in data.items():
        prop_schema = properties.get(key) if isinstance(properties, dict) else None
        if value is None:
            if key in required or _schema_allows_null(prop_schema):
                out[key] = None
            continue
        if isinstance(value, dict) and isinstance(prop_schema, dict):
            out[key] = _strip_optional_nulls(value, prop_schema)
        else:
            out[key] = value
    return out


def validate_output(data: Any, schema: dict[str, Any]) -> tuple[bool, bool, list[str]]:
    """Validate extracted ``data`` against ``schema``.

    Returns ``(schema_valid, strict_schema_valid, validation_errors)`` where:
    - ``schema_valid`` validates ``data`` with optional non-nullable ``None``
      placeholders omitted (mode: ``strict_optional_null_omitted``).
    - ``strict_schema_valid`` records the unmodified ``jsonschema.validate()``
      result on the raw returned ``data``.
    - ``validation_errors`` lists human-readable messages from validation.
    """
    if not isinstance(schema, dict):
        return False, False, ["Schema must be a JSON object dict."]

    validator_cls = jsonschema.validators.validator_for(schema)
    try:
        validator_cls.check_schema(schema)
    except jsonschema.SchemaError as exc:
        return False, False, [f"Invalid schema: {exc.message}"]

    validator = validator_cls(schema)

    strict_valid = True
    try:
        jsonschema.validate(instance=data, schema=schema)
    except jsonschema.ValidationError:
        strict_valid = False

    normalized = _strip_optional_nulls(data, schema)
    errors = sorted(validator.iter_errors(normalized), key=lambda e: list(e.path))
    error_msgs = [
        f"{'.'.join(str(p) for p in err.path) or '<root>'}: {err.message}"
        for err in errors
    ]
    return len(error_msgs) == 0, strict_valid, error_msgs


class VoiceToJsonEngine:
    """Self-contained local Voice-to-JSON inference engine (LLD 04)."""

    def __init__(
        self,
        tinyasr_model_path: str | Path,
        potion_int8_dir: str | Path,
        *,
        asr_backend: ASRBackend | None = None,
        lib_path: str | Path | None = None,
        vad_path: str | Path | None = None,
        lang: str = "en",
        beam: int = 0,
        num_threads: int = 1,
        threshold: float = 0.28,
        fallback_threshold: float = 0.45,
        extractor: Any | None = None,
    ) -> None:
        self.tinyasr_model_path = Path(tinyasr_model_path)
        self.potion_int8_dir = Path(potion_int8_dir)
        self.threshold = float(threshold)
        self.fallback_threshold = float(fallback_threshold)
        self._owns_asr = asr_backend is None

        if asr_backend is not None:
            self.asr_backend: ASRBackend = asr_backend
        else:
            self.asr_backend = TinyASRFFI(
                self.tinyasr_model_path,
                lib_path=lib_path,
                vad_path=vad_path,
                lang=lang,
                beam=beam,
                num_threads=num_threads,
            )

        if extractor is not None:
            self.extractor = extractor
        else:
            from src.binder.embedder import Int8StaticEmbedder
            from src.binder.extractor import VoiceSchemaExtractor

            embedder = Int8StaticEmbedder(self.potion_int8_dir)
            self.extractor = VoiceSchemaExtractor(
                embedder,
                threshold=self.threshold,
                fallback_threshold=self.fallback_threshold,
            )

    def extract(
        self,
        audio_pcm_16k: np.ndarray,
        schema: dict[str, Any],
        *,
        sample_rate: int = TARGET_SAMPLE_RATE,
        enable_fallback: bool = True,
        max_chunk_sec: float = DEFAULT_MAX_CHUNK_SEC,
    ) -> dict[str, Any]:
        """Transcribe audio and extract schema-validated JSON.

        Returns a dict containing:
        - ``transcript``: clean transcript with inline tags removed
        - ``data``: extracted JSON payload matching ``schema``
        - ``meta``: timing breakdown, chunk count, raw spans, and schema
          validation results (including ``validation_mode`` and
          ``strict_schema_valid``).
        """
        t_total_start = time.perf_counter()

        processed = preprocess_audio(audio_pcm_16k, sample_rate=sample_rate)
        chunks = chunk_audio_vad(
            processed,
            max_chunk_sec=max_chunk_sec,
            sample_rate=TARGET_SAMPLE_RATE,
        )

        t_asr_start = time.perf_counter()
        chunk_texts: list[str] = []
        for chunk in chunks:
            if chunk.size == 0:
                continue
            text = self.asr_backend.transcribe(chunk)
            if text and text.strip():
                chunk_texts.append(text.strip())
        tagged_transcript = " ".join(chunk_texts)
        asr_ms = (time.perf_counter() - t_asr_start) * 1000.0

        t_bind_start = time.perf_counter()
        bound = self.extractor.extract(
            tagged_transcript,
            schema,
            enable_fallback=enable_fallback,
        )
        bind_ms = (time.perf_counter() - t_bind_start) * 1000.0

        data = bound["data"]
        transcript = bound["transcript"]
        raw_spans = bound.get("raw_spans", [])

        schema_valid, strict_schema_valid, validation_errors = validate_output(data, schema)
        total_ms = (time.perf_counter() - t_total_start) * 1000.0

        return {
            "transcript": transcript,
            "data": data,
            "meta": {
                "asr_ms": asr_ms,
                "bind_ms": bind_ms,
                "total_ms": total_ms,
                "num_chunks": len(chunks),
                "tagged_transcript": tagged_transcript,
                "raw_spans": raw_spans,
                "schema_valid": schema_valid,
                "strict_schema_valid": strict_schema_valid,
                "validation_mode": VALIDATION_MODE,
                "validation_errors": validation_errors,
            },
        }

    def close(self) -> None:
        if self._owns_asr and hasattr(self.asr_backend, "close"):
            self.asr_backend.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
