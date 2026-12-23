import pytest

from awere_ai_llm_agent import jsonschema_subset


@pytest.mark.parametrize(("value", "valid"), [
    (["ok", "yes"], True), (["no"], True), ([], False), (["toolong"], False),
    (["ok", "yes", "no"], False), (["ok", 1], False), (["maybe"], False),
])
def test_array_length_string_length_and_enum(value, valid):
    schema = {
        "type": ["array", "null"], "minItems": 1, "maxItems": 2,
        "items": {"type": "string", "minLength": 2, "maxLength": 3, "enum": ["ok", "no", "yes"]},
    }
    jsonschema_subset.check(schema)
    assert jsonschema_subset.validates(value, schema) == valid


def test_nested_constants_and_schema_for_additional_properties():
    schema = {
        "type": "object",
        "properties": {"flag": {"const": [True, {"name": "example"}]}},
        "additionalProperties": {"type": "number", "maximum": 2},
    }
    jsonschema_subset.check(schema)
    assert jsonschema_subset.validates({"flag": [True, {"name": "example"}], "extra": 2}, schema)
    assert not jsonschema_subset.validates({"flag": [1, {"name": "example"}]}, schema)
    assert not jsonschema_subset.validates({"extra": 3}, schema)
