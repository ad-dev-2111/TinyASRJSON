"""LLD 03 Zero-Shot Semantic Schema Binder package.

Part A symbols are imported directly; Part B symbols are resolved lazily via
``__getattr__`` so concurrent modules remain decoupled.
"""

from __future__ import annotations

from typing import Any

from src.binder.embedder import Int8StaticEmbedder
from src.binder.schema_flatten import SchemaField, flatten_schema, unflatten_data
from src.binder.tag_parser import ExtractedSpan, ForgivingTagParser

__all__ = [
    "ExtractedSpan",
    "ForgivingTagParser",
    "Int8StaticEmbedder",
    "SchemaField",
    "VoiceSchemaExtractor",
    "coerce_value",
    "flatten_schema",
    "parse_spoken_number",
    "unflatten_data",
]


def __getattr__(name: str) -> Any:
    if name == "VoiceSchemaExtractor":
        from src.binder.extractor import VoiceSchemaExtractor

        return VoiceSchemaExtractor
    if name == "parse_spoken_number":
        from src.binder.coercer import parse_spoken_number

        return parse_spoken_number
    if name == "coerce_value":
        from src.binder.coercer import coerce_value

        return coerce_value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
