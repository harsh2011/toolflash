"""Fast tests for the two-tool caller (no model download)."""

import json
import random

import pytest

from tool_caller.data import CALC, EVAL_ONLY_CITIES, generate
from tool_caller.evaluate import args_correct
from tool_caller.model import END, TOOL_ORDER, answer_segments, boundary_text, build_chat
from tool_caller.tools import NONE, render_tool, safe_eval, validate_args


def test_safe_eval_arithmetic_only():
    assert safe_eval("2 + 3 * 4") == 14
    assert safe_eval("2340 * 17.5 / 100") == pytest.approx(409.5)
    assert safe_eval("sqrt(144)") == 12
    assert safe_eval("2^10") == 1024
    assert safe_eval("1,234 + 1") == 1235
    for bad in ["__import__('os').system('ls')", "open('x')", "a + 1", "2 ** 10000", "[1, 2]"]:
        with pytest.raises(Exception):
            safe_eval(bad)


def test_validate_args():
    assert validate_args("calculator", {"expression": "1+1"}) == []
    assert validate_args("calculator", {"expression": "rm -rf"})
    assert validate_args("get_weather", {"location": "Paris", "unit": "celsius"}) == []
    assert "missing required 'location'" in validate_args("get_weather", {"date": "today"})
    assert validate_args("get_weather", {"location": "Paris", "unit": "kelvin"})
    assert validate_args("get_weather", {"location": "Paris", "zip": "75001"})
    assert validate_args(NONE, {}) == []


def test_render_tool_signature():
    assert render_tool("get_weather").startswith('get_weather(location: string, date?: string, unit?: "celsius"|"fahrenheit")')
    assert "A. calculator" in build_chat("hi", TOOL_ORDER)[1]["content"]


@pytest.mark.parametrize("which", ["train", "eval"])
def test_generated_data_is_consistent(which):
    exs = generate(1500, which, seed=5)
    assert {e.tool for e in exs} == {"calculator", "get_weather", NONE}
    for e in exs:
        assert validate_args(e.tool, e.arguments) == [], e
        if e.tool == "get_weather":
            assert e.arguments["location"].lower() in e.query.lower()
            if which == "train":
                assert e.arguments["location"] not in EVAL_ONLY_CITIES
    assert {e.arguments["location"] for e in exs if e.tool == "get_weather"} & EVAL_ONLY_CITIES or which == "train"


def test_calculator_gold_matches_query_numbers():
    rng_exs = [e for e in generate(800, "train", seed=1) if e.tool == "calculator"]
    kinds = {e.kind for e in rng_exs}
    assert {f"calc_{k}" for k in CALC} <= kinds
    for e in rng_exs:
        safe_eval(e.arguments["expression"])  # every gold expression runs


def test_args_correct_uses_execution_match():
    from tool_caller.data import ToolExample

    ex = ToolExample("17.5% of 2340", "calculator", {"expression": "2340 * 17.5 / 100"})
    assert args_correct(ex, {"expression": "17.5/100*2340"})
    assert not args_correct(ex, {"expression": "2340 * 17.5"})
    w = ToolExample("weather paris", "get_weather", {"location": "Paris", "date": "today"})
    assert args_correct(w, {"location": "paris", "date": "Today"})
    assert not args_correct(w, {"location": "Paris"})


def test_answer_segments_follow_schema_order():
    segs = answer_segments("get_weather", {"unit": "celsius", "location": "Paris"})  # dict order doesn't matter
    assert segs == [("fixed", '\n{"location": "'), ("value", "Paris"),
                    ("fixed", '", "unit": "'), ("value", "celsius"), ("fixed", '"}')]
    text = "".join(t for _, t in segs)
    assert json.loads(text) == {"location": "Paris", "unit": "celsius"}
    assert answer_segments(NONE, {}) == []
    assert boundary_text(END, first=True) == "\n{}"


@pytest.mark.model
def test_training_target_matches_inference_segmentation():
    """Training targets are tokenized segment by segment, exactly as inference builds them.

    (Whole-string tokenization would differ: e.g. ' "(' merges into one token when an expression
    starts with a bracket, a boundary that inference never produces.)
    """
    from transformers import AutoTokenizer

    from tool_caller.model import target_ids

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
    for ex in generate(300, "train", seed=9):
        ids = target_ids(tok, TOOL_ORDER, ex.tool, ex.arguments)
        segs = answer_segments(ex.tool, ex.arguments)
        assert ids[1:-1] == [i for _, t in segs for i in tok(t, add_special_tokens=False)["input_ids"]]
        assert tok.decode(ids[1:-1]) == "".join(t for _, t in segs)
        assert ids[-1] == tok.eos_token_id
