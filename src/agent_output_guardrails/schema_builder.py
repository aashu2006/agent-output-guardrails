"""Build a Pydantic model from user-supplied schema text.

Two input forms are accepted:

1. A simple field map: {"customer": "str", "amount": "int", "tags": "list[str]", "note": "str?"}
   Types: str, int, float, bool, list, dict, list[<type>], a nested {field: type} map, or a
   list holding one nested map ([{"sku": "str"}]). A trailing "?" makes the field optional.
2. A JSON Schema object ({"type": "object", "properties": {...}, "required": [...]}).
   Supports string/integer/number/boolean/array/object/null, enum, nested objects, and
   "type": [..., "null"] for optional values. $ref / anyOf / oneOf are not supported.

Every problem raises SchemaSpecError with a message that is safe to show to the user.
"""

import json
import keyword
import re
from typing import Any, Literal, Optional, get_args, get_origin

from pydantic import BaseModel, ConfigDict, create_model

MAX_FIELDS = 50
MAX_DEPTH = 5
MAX_SPEC_CHARS = 10_000

_IDENT = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,63}$")
_LIST_OF = re.compile(r"^(?:list|array)\s*\[\s*(.+?)\s*\]$", re.I)

_SIMPLE_TYPES: dict[str, Any] = {
    "str": str, "string": str, "text": str,
    "int": int, "integer": int,
    "float": float, "number": float,
    "bool": bool, "boolean": bool,
    "list": list, "array": list,
    "dict": dict, "object": dict,
}
_JSON_TYPES: dict[str, Any] = {
    "string": str, "integer": int, "number": float, "boolean": bool,
}


class SchemaSpecError(ValueError):
    """The schema text could not be turned into a model. Message is user-facing."""


def _check_name(name: Any, path: str) -> str:
    if not isinstance(name, str) or not _IDENT.match(name) or keyword.iskeyword(name) \
            or name.startswith("model_"):
        raise SchemaSpecError(
            f"invalid field name {str(name)[:40]!r} at {path or 'root'}: use letters, digits and "
            "underscores, starting with a letter (and not 'model_...')"
        )
    return name


class _Builder:
    def __init__(self) -> None:
        self.fields = 0
        self.models = 0

    def _count(self, path: str) -> None:
        self.fields += 1
        if self.fields > MAX_FIELDS:
            raise SchemaSpecError(f"too many fields (max {MAX_FIELDS})")

    def _model(self, fields: dict[str, Any], path: str) -> type[BaseModel]:
        self.models += 1
        name = "Model" if not path else "Model_" + re.sub(r"\W", "_", path)
        try:
            # NaN / Infinity are rejected in float fields
            return create_model(name, __config__=ConfigDict(allow_inf_nan=False), **fields)
        except Exception as e:  # pydantic refuses something we did not anticipate
            raise SchemaSpecError(f"cannot build model at {path or 'root'}: {type(e).__name__}") from None

    # ---- simple {field: type} map -------------------------------------------------
    def simple_type(self, spec: Any, path: str, depth: int) -> Any:
        if depth > MAX_DEPTH:
            raise SchemaSpecError(f"schema nested too deeply (max {MAX_DEPTH} levels)")
        if isinstance(spec, dict):
            return self.simple_map(spec, path, depth + 1)
        if isinstance(spec, list):
            if len(spec) != 1:
                raise SchemaSpecError(f"{path}: a list type must hold exactly one item type, e.g. [\"str\"]")
            return list[self.simple_type(spec[0], path + "[]", depth + 1)]
        if not isinstance(spec, str):
            raise SchemaSpecError(f"{path}: type must be a string like \"str\", got {type(spec).__name__}")
        text = spec.strip()
        m = _LIST_OF.match(text)
        if m:
            return list[self.simple_type(m.group(1), path + "[]", depth + 1)]
        t = _SIMPLE_TYPES.get(text.lower())
        if t is None:
            raise SchemaSpecError(
                f"{path}: unknown type {text[:30]!r} (use str, int, float, bool, list, dict, list[str], ...)"
            )
        return t

    def simple_map(self, spec: dict, path: str, depth: int) -> type[BaseModel]:
        if not spec:
            raise SchemaSpecError(f"{path or 'root'}: schema has no fields")
        fields: dict[str, Any] = {}
        for raw_name, raw_type in spec.items():
            optional = False
            if isinstance(raw_type, str) and raw_type.strip().endswith("?"):
                optional, raw_type = True, raw_type.strip()[:-1]
            name = _check_name(raw_name, path)
            self._count(path)
            sub = f"{path}.{name}" if path else name
            t = self.simple_type(raw_type, sub, depth)
            fields[name] = (Optional[t], None) if optional else (t, ...)
        return self._model(fields, path)

    # ---- JSON Schema ----------------------------------------------------------------
    def json_type(self, node: Any, path: str, depth: int) -> Any:
        if depth > MAX_DEPTH:
            raise SchemaSpecError(f"schema nested too deeply (max {MAX_DEPTH} levels)")
        if not isinstance(node, dict):
            raise SchemaSpecError(f"{path}: each property must be a JSON Schema object")
        for unsupported in ("$ref", "anyOf", "oneOf", "allOf"):
            if unsupported in node:
                raise SchemaSpecError(f"{path}: '{unsupported}' is not supported in this demo")

        if "enum" in node:
            values = node["enum"]
            if not isinstance(values, list) or not values or not all(
                isinstance(v, (str, int, float, bool)) for v in values
            ):
                raise SchemaSpecError(f"{path}: enum must be a non-empty list of scalars")
            return Literal[tuple(values)]

        jtype = node.get("type")
        nullable = False
        if isinstance(jtype, list):
            kinds = [k for k in jtype if k != "null"]
            nullable = len(kinds) != len(jtype)
            if len(kinds) != 1:
                raise SchemaSpecError(f"{path}: only one non-null type per field is supported")
            jtype = kinds[0]
        if jtype is None and "properties" in node:
            jtype = "object"

        if jtype in _JSON_TYPES:
            t = _JSON_TYPES[jtype]
        elif jtype == "array":
            items = node.get("items")
            t = list[self.json_type(items, path + "[]", depth + 1)] if items is not None else list
        elif jtype == "object":
            t = self.json_object(node, path, depth + 1) if node.get("properties") else dict
        elif jtype == "null":
            return type(None)
        else:
            raise SchemaSpecError(f"{path}: unsupported or missing type {str(jtype)[:30]!r}")
        return Optional[t] if nullable else t

    def json_object(self, node: dict, path: str, depth: int) -> type[BaseModel]:
        props = node.get("properties")
        if not isinstance(props, dict) or not props:
            raise SchemaSpecError(f"{path or 'root'}: 'properties' must be a non-empty object")
        required = node.get("required", [])
        if not isinstance(required, list):
            raise SchemaSpecError(f"{path or 'root'}: 'required' must be a list")
        fields: dict[str, Any] = {}
        for raw_name, sub_node in props.items():
            name = _check_name(raw_name, path)
            self._count(path)
            sub = f"{path}.{name}" if path else name
            t = self.json_type(sub_node, sub, depth)
            fields[name] = (t, ...) if name in required else (Optional[t], None)
        return self._model(fields, path)


def _looks_like_json_schema(spec: dict) -> bool:
    return isinstance(spec.get("properties"), dict) or spec.get("type") == "object"


def build_model(spec: str | dict) -> type[BaseModel]:
    """Turns schema text (or an already-parsed dict) into a Pydantic model class."""
    if isinstance(spec, str):
        if len(spec) > MAX_SPEC_CHARS:
            raise SchemaSpecError(f"schema text too long (max {MAX_SPEC_CHARS} characters)")
        if not spec.strip():
            raise SchemaSpecError("schema is empty")
        try:
            spec = json.loads(spec)
        except json.JSONDecodeError as e:
            raise SchemaSpecError(f"schema is not valid JSON: {e.msg} (line {e.lineno}, column {e.colno})") from None
    if not isinstance(spec, dict):
        raise SchemaSpecError("schema must be a JSON object")
    builder = _Builder()
    if _looks_like_json_schema(spec):
        if spec.get("type", "object") != "object":
            raise SchemaSpecError("top-level JSON Schema must have \"type\": \"object\"")
        return builder.json_object(spec, "", 1)
    return builder.simple_map(spec, "", 1)


def sample_instance(model: type[BaseModel]) -> dict:
    """A minimal valid instance (placeholder values) for a model built by build_model."""
    return {name: _sample(f.annotation, name) for name, f in model.model_fields.items()}


def _sample(t: Any, name: str) -> Any:
    origin = get_origin(t)
    if origin is Literal:
        return get_args(t)[0]
    if origin is list:
        args = get_args(t)
        return [_sample(args[0], name)] if args else []
    if origin is not None:  # Optional[X] / Union[X, None]
        args = [a for a in get_args(t) if a is not type(None)]
        return _sample(args[0], name) if args else None
    if isinstance(t, type) and issubclass(t, BaseModel):
        return sample_instance(t)
    return {str: f"example {name}", int: 1, float: 1.0, bool: False, list: [], dict: {}}.get(t)
