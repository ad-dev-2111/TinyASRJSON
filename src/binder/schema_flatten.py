"""Recursive JSON Schema flattener and dot-path unflattener (LLD 03)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class SchemaField:
    """Flattened leaf field metadata extracted from a JSON Schema."""

    path: str
    type: str
    description: str
    format: str
    enum: list[Any] | None = None
    items_type: str | None = None
    items_enum: list[Any] | None = None
    required: bool = False


def _resolve_type(prop: dict[str, Any]) -> str:
    """Resolve JSON Schema ``type`` (including union lists like ``['string', 'null']``)."""
    raw_type = prop.get("type")
    if isinstance(raw_type, str):
        return raw_type
    if isinstance(raw_type, list):
        non_null = [t for t in raw_type if isinstance(t, str) and t != "null"]
        if non_null:
            return non_null[0]
        if "null" in raw_type:
            return "null"
    if "properties" in prop and isinstance(prop["properties"], dict):
        return "object"
    if "items" in prop:
        return "array"
    return "string"


def flatten_schema(schema: dict[str, Any]) -> list[SchemaField]:
    """Recursively flatten nested JSON Schema ``properties`` into dot-notation fields."""
    fields: list[SchemaField] = []

    def _walk(node: dict[str, Any], prefix: str) -> None:
        properties = node.get("properties")
        if not isinstance(properties, dict):
            return
        required_raw = node.get("required")
        required_set = set(required_raw) if isinstance(required_raw, list) else set()

        for name, prop in properties.items():
            if not isinstance(prop, dict):
                continue
            path = f"{prefix}{name}" if prefix else str(name)
            field_type = _resolve_type(prop)
            sub_props = prop.get("properties")

            if field_type == "object" and isinstance(sub_props, dict) and sub_props:
                _walk(prop, f"{path}.")
                continue

            raw_enum = prop.get("enum")
            enum_values = list(raw_enum) if isinstance(raw_enum, list) else None

            items_type: str | None = None
            items_enum: list[Any] | None = None
            if field_type == "array":
                items = prop.get("items")
                if isinstance(items, dict):
                    items_type = _resolve_type(items)
                    raw_items_enum = items.get("enum")
                    if isinstance(raw_items_enum, list):
                        items_enum = list(raw_items_enum)

            fields.append(
                SchemaField(
                    path=path,
                    type=field_type,
                    description=str(prop.get("description") or ""),
                    format=str(prop.get("format") or ""),
                    enum=enum_values,
                    items_type=items_type,
                    items_enum=items_enum,
                    required=name in required_set,
                )
            )

    if isinstance(schema, dict):
        _walk(schema, "")
    return fields


def unflatten_data(
    flat: dict[str, Any], schema: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Reconstruct nested dicts from dot-notation keys."""
    del schema  # Reserved for future schema-guided defaults/ordering.
    result: dict[str, Any] = {}
    for path, value in flat.items():
        parts = str(path).split(".")
        cursor: dict[str, Any] = result
        for part in parts[:-1]:
            existing = cursor.get(part)
            if not isinstance(existing, dict):
                existing = {}
                cursor[part] = existing
            cursor = existing
        cursor[parts[-1]] = value
    return result
