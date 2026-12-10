"""Integration test against the real base model (downloads ~1.6 GB). Run: pytest -m model"""

import pytest

pytestmark = pytest.mark.model


def test_tool_caller_output_is_always_well_formed():
    """Even the untrained model must produce schema-valid structure under schema-guided decoding."""
    from tool_caller.model import ToolCaller
    from tool_caller.tools import TOOLS

    tc = ToolCaller.load("Qwen/Qwen3.5-0.8B")
    for q in ["What is 12 times 7?", "weather in Paris tomorrow in fahrenheit"]:
        c = tc.call(q)
        assert abs(sum(c.tool_probabilities.values()) - 1) < 1e-3
        if c.tool != "none":
            spec = TOOLS[c.tool]["parameters"]
            assert set(c.arguments) <= set(spec)
            assert all(k in c.arguments for k, d in spec.items() if d["required"])
            assert c.arguments.get("unit", "celsius") in ("celsius", "fahrenheit")
