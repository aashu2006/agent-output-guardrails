import pytest

from agent_output_guardrails.schema_builder import SchemaSpecError, build_model, sample_instance


def test_simple_map():
    M = build_model('{"customer": "str", "amount": "int", "paid": "bool", "note": "str?"}')
    m = M.model_validate({"customer": "Acme", "amount": 5, "paid": True})
    assert m.note is None
    with pytest.raises(Exception):
        M.model_validate({"customer": "Acme", "amount": "lots", "paid": True})


def test_simple_map_lists_and_nesting():
    M = build_model({"tags": "list[str]", "lines": [{"sku": "str", "qty": "int"}], "meta": {"ok": "bool"}})
    m = M.model_validate({"tags": ["a"], "lines": [{"sku": "x", "qty": 2}], "meta": {"ok": True}})
    assert m.lines[0].qty == 2
    assert m.model_dump() == {"tags": ["a"], "lines": [{"sku": "x", "qty": 2}], "meta": {"ok": True}}


def test_json_schema():
    M = build_model({
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
            "confidence": {"type": "number"},
            "label": {"enum": ["yes", "no"]},
            "sources": {"type": "array", "items": {"type": "string"}},
            "extra": {"type": ["string", "null"]},
        },
        "required": ["answer", "label"],
    })
    m = M.model_validate({"answer": "Paris", "label": "yes"})
    assert m.confidence is None
    with pytest.raises(Exception):
        M.model_validate({"answer": "Paris", "label": "maybe"})


@pytest.mark.parametrize("spec, msg", [
    ("", "empty"),
    ("{not json", "not valid JSON"),
    ("[1, 2]", "JSON object"),
    ("{}", "no fields"),
    ('{"a": "banana"}', "unknown type"),
    ('{"first-name": "str"}', "invalid field name"),
    ('{"model_x": "str"}', "invalid field name"),
    ('{"class": "str"}', "invalid field name"),
    ('{"a": 5}', "type must be a string"),
    ('{"type": "object", "properties": {"a": {"$ref": "#/x"}}}', "not supported"),
    ('{"type": "object", "properties": {"a": {"type": "wat"}}}', "unsupported"),
    ('{"type": "object", "properties": {}}', "non-empty"),
    ('{"a": {"b": {"c": {"d": {"e": {"f": "str"}}}}}}', "nested too deeply"),
])
def test_bad_specs_raise_clear_error(spec, msg):
    with pytest.raises(SchemaSpecError, match=msg):
        build_model(spec)


def test_too_many_fields():
    with pytest.raises(SchemaSpecError, match="too many fields"):
        build_model({f"f{i}": "str" for i in range(60)})


def test_sample_instance_is_valid():
    M = build_model({"a": "str", "b": "int?", "c": [{"d": "float"}], "e": "list[bool]"})
    M.model_validate(sample_instance(M))
    J = build_model({"type": "object", "properties": {"x": {"enum": ["p", "q"]}}, "required": ["x"]})
    assert sample_instance(J) == {"x": "p"}


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_built_models_reject_nan_and_infinity(bad):
    from pydantic import ValidationError
    for M in (build_model({"x": "float", "inner": {"y": "float"}}),
              build_model({"type": "object", "properties": {"x": {"type": "number"}}})):
        with pytest.raises(ValidationError):
            M.model_validate({"x": bad, "inner": {"y": 1.0}})
    nested = build_model({"x": "float", "inner": {"y": "float"}})
    with pytest.raises(ValidationError):
        nested.model_validate({"x": 1.0, "inner": {"y": bad}})
