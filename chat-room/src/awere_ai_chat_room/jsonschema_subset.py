"""Check and apply the JSON Schema subset accepted for structured output."""

import json
import math
from decimal import Decimal


# Python otherwise accepts these as JSON, but they are outside the JSON grammar.
def _invalid_constant(value):
    raise ValueError(f"{value} is not valid JSON")


def _finite_float(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("JSON number is outside the supported range")
    return result


def loads(value):
    return json.loads(value, parse_constant=_invalid_constant, parse_float=_finite_float)


def _number(value):
    return type(value) in (int, float)


def _integer(value):
    return type(value) is int or (type(value) is float and value.is_integer())


TYPES = {
    "object": lambda value: isinstance(value, dict),
    "array": lambda value: isinstance(value, list),
    "string": lambda value: isinstance(value, str),
    "number": _number,
    "integer": _integer,
    "boolean": lambda value: type(value) is bool,
    "null": lambda value: value is None,
}
LENGTHS = {"minLength", "maxLength", "minItems", "maxItems"}
BOUNDS = {"minimum", "maximum"}
KEYWORDS = {
    "type", "properties", "required", "additionalProperties", "items", "enum", "const",
    *LENGTHS, *BOUNDS,
}
PLAIN_KEYWORDS = {"type", "properties", "required", "description"}


def check(schema, *, plain=False):
    """Raise ValueError for unsupported keywords or malformed supported keywords."""
    if type(schema) is bool and not plain:
        return
    if not isinstance(schema, dict):
        raise ValueError("expected a schema object" if plain else "expected a schema object or boolean")
    for key, value in schema.items():
        if key not in (PLAIN_KEYWORDS if plain else KEYWORDS):
            raise ValueError(f"unsupported JSON Schema keyword {key!r}")
        if key == "type":
            names = value if isinstance(value, list) else [value]
            if not names or any(not isinstance(name, str) or name not in TYPES for name in names):
                raise ValueError("invalid JSON Schema type")
            if len(set(names)) != len(names):
                raise ValueError("duplicate JSON Schema type")
        elif key == "properties":
            if not isinstance(value, dict):
                raise ValueError("properties must be an object")
            for child in value.values():
                check(child, plain=plain)
        elif key == "description" and not isinstance(value, str):
            raise ValueError("description must be a string")
        elif key in ("additionalProperties", "items"):
            check(value)
        elif key == "required":
            if not isinstance(value, list) or not all(isinstance(name, str) for name in value):
                raise ValueError("required must be an array of strings")
            if len(set(value)) != len(value):
                raise ValueError("required properties must be unique")
        elif key == "enum" and (not isinstance(value, list) or not value):
            raise ValueError("enum must be a nonempty array")
        elif key in LENGTHS and (type(value) is not int or value < 0):
            raise ValueError(f"{key} must be a nonnegative integer")
        elif key in BOUNDS and not _number(value):
            raise ValueError(f"{key} must be a number")


def _equal(left, right):
    if _number(left) and _number(right):
        return Decimal(str(left)) == Decimal(str(right))
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_equal(left[k], right[k]) for k in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(_equal(a, b) for a, b in zip(left, right))
    return left == right


def validates(value, schema):
    if type(schema) is bool:
        return schema
    if "type" in schema:
        types = schema["type"]
        if isinstance(types, str):
            types = [types]
        if not any(TYPES[name](value) for name in types):
            return False
    if "enum" in schema and not any(_equal(value, item) for item in schema["enum"]):
        return False
    if "const" in schema and not _equal(value, schema["const"]):
        return False
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        extra = schema.get("additionalProperties", True)
        return all(key in value for key in schema.get("required", [])) and all(
            validates(item, properties.get(key, extra)) for key, item in value.items()
        )
    if isinstance(value, list):
        return schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", len(value)) and all(
            validates(item, schema.get("items", True)) for item in value
        )
    if isinstance(value, str):
        return schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", len(value))
    if _number(value):
        return schema.get("minimum", value) <= value <= schema.get("maximum", value)
    return True


def check_format(format):
    if format is None:
        return
    if format.kind == "json_schema":
        if format.schema is None:
            raise ValueError("json_schema requires a schema")
        check(format.schema)
    elif format.schema is not None or format.name is not None:
        raise ValueError("json_object does not take a schema or name")
