"""Integration tests against real models (the base model downloads ~1.6 GB). Run: pytest -m model"""

from pathlib import Path

import pytest

from toolflash.models import default_adapter, default_base

pytestmark = pytest.mark.model

# A BFCL-style function set with numbers, arrays, booleans and enums.
FUNCTIONS = [
    {"name": "triangle_properties.get", "description": "Area and perimeter of a triangle from its sides.",
     "parameters": {"type": "dict", "required": ["side1", "side2", "side3"], "properties": {
         "side1": {"type": "integer", "description": "First side."},
         "side2": {"type": "integer", "description": "Second side."},
         "side3": {"type": "integer", "description": "Third side."},
         "get_area": {"type": "boolean", "description": "Return the area. Default true."}}}},
    {"name": "math.mean", "description": "Mean of a list of numbers.",
     "parameters": {"type": "dict", "required": ["numbers"], "properties": {
         "numbers": {"type": "array", "items": {"type": "float"}, "description": "The numbers."},
         "rounding": {"type": "integer", "description": "Decimal places."}}}},
    {"name": "weather.get", "description": "Weather for a city.",
     "parameters": {"type": "dict", "required": ["city"], "properties": {
         "city": {"type": "string", "description": "City name."},
         "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "description": "Temperature unit."}}}},
    "none",
]
QUERIES = ["What are the area and perimeter of a triangle with sides 3, 4 and 5?",
           "Average of 2.5, 7 and 10 please, rounded to 1 decimal",
           "Weather in Lisbon in fahrenheit", "Tell me a joke"]


@pytest.fixture(scope="module")
def base_fp32():
    from toolflash.model import ToolCaller

    tc = ToolCaller.load(default_base())
    tc.model = tc.model.float()  # exact comparisons between decoders
    return tc


def test_schema_guided_output_is_always_well_formed(base_fp32):
    """Even the untrained model gives schema-valid structure when code writes it."""
    from toolflash import schema

    specs = {t["name"]: t for t in schema.normalize_all(FUNCTIONS)}
    for q in QUERIES:
        for mode in ["multipass", "cache", "cache+spec"]:
            c = base_fp32.call(q, FUNCTIONS, mode=mode)
            assert abs(sum(c.tool_probabilities.values()) - 1) < 1e-3
            if c.tool != "none":
                assert schema.validate(specs[c.tool], c.arguments) == [] or c.errors, (q, mode, c.arguments)
                assert set(c.arguments) <= set(specs[c.tool]["parameters"])


def test_schema_guided_decoders_agree_on_the_base_model(base_fp32):
    """multipass, cache and cache+spec: same function and arguments (numbers, arrays, booleans, enums)."""
    for q in QUERIES:
        ref = base_fp32.call(q, FUNCTIONS, mode="multipass")
        for mode in ["cache", "cache+spec"]:
            c = base_fp32.call(q, FUNCTIONS, mode=mode)
            assert (c.tool, c.arguments) == (ref.tool, ref.arguments), (q, mode)
            assert abs(c.argument_confidence - ref.argument_confidence) < 1e-3, (q, mode)
            assert c.stats["positions"] <= ref.stats["positions"], (q, mode)


def test_json_spec_is_exact_on_the_base_model(base_fp32):
    """Guessing never changes the output: same text as generating the parameter JSON one token per call."""
    from toolflash import schema

    specs = schema.normalize_all(FUNCTIONS)
    for q in QUERIES:
        plain = base_fp32._call_json_spec(q, specs, speculative=False)
        spec = base_fp32._call_json_spec(q, specs, speculative=True)
        assert spec.text == plain.text and spec.arguments == plain.arguments, q


def test_full_spec_is_exact_on_the_base_model(base_fp32):
    """full+spec: same text as one-token-per-call generation and the same call as full-json, in fewer model calls."""
    from toolflash import schema

    specs = schema.normalize_all(FUNCTIONS)
    calls_plain = calls_spec = 0
    for q in QUERIES:
        plain = base_fp32._call_full_spec(q, specs, speculative=False)
        spec = base_fp32._call_full_spec(q, specs, speculative=True)
        ref = base_fp32.call(q, FUNCTIONS, mode="full-json")
        assert spec.text == plain.text, q  # exact: guessing never changes the text
        assert (spec.tool, spec.arguments) == (ref.tool, ref.arguments), q
        calls_plain += plain.stats["forward_calls"]
        calls_spec += spec.stats["forward_calls"]
    assert calls_spec < calls_plain


def test_all_decoders_agree_on_the_trained_adapter():
    from toolflash.model import ToolCaller

    adapter = Path(default_adapter())
    if not (adapter / "adapter_config.json").exists():
        pytest.skip(f"needs a trained adapter at {adapter}")
    tc = ToolCaller.load(str(adapter))
    tc.model = tc.model.float()
    for q in ["gonna be chilly in Reykjavik on sunday?", "What is 17.5% of 2,340?",
              "temperature in Oslo tomorrow in fahrenheit", "hi there", "Split $84.60 between 3 people"]:
        ref = tc.call(q, mode="multipass")
        for mode in ["cache", "cache+spec", "json+spec"]:
            c = tc.call(q, mode=mode)
            assert (c.tool, c.arguments) == (ref.tool, ref.arguments), (q, mode)


@pytest.mark.model
def test_learned_adapter_needs_no_function_list():
    """A learned-set adapter picks the right tool and valid arguments from the request alone."""
    from toolflash.model import ToolCaller

    adapter = Path(default_adapter() + "-learned")
    if not (adapter / "adapter_config.json").exists():
        pytest.skip(f"needs a learned-set adapter at {adapter} (configs/tools.yaml --prompt learned)")
    tc = ToolCaller.load(str(adapter))
    tc.model = tc.model.float()
    for q, tool in [("What is 17.5% of 2,340?", "calculator"), ("temperature in Oslo tomorrow", "get_weather"),
                    ("hi there", "none")]:
        c = tc.call(q, mode="learned")
        assert c.tool == tool and c.valid, (q, c.tool, c.arguments, c.errors)
        assert c.stats["positions"] < 120  # no function list, no parameter JSON
