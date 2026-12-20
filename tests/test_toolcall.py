"""Fast tests: tools, data, schemas, decoding logic, BFCL scoring (no model download)."""

import json
import random

import pytest

from toolflash.data import CALC, EVAL_ONLY_CITIES, generate
from toolflash.evaluate import args_correct, evaluate
from toolflash.model import END, MODES, TOOL_ORDER, answer_segments, boundary_text, build_chat
from toolflash.models import hf_id
from toolflash.tools import NONE, render_tool, safe_eval, validate_args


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
    assert validate_args("get_weather", {"location": "   "})
    assert validate_args("get_weather", {"location": 123})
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
    from toolflash.data import ToolExample

    ex = ToolExample("17.5% of 2340", "calculator", {"expression": "2340 * 17.5 / 100"})
    assert args_correct(ex, {"expression": "17.5/100*2340"})
    assert not args_correct(ex, {"expression": "2340 * 17.5"})
    w = ToolExample("weather paris", "get_weather", {"location": "Paris", "date": "today"})
    assert args_correct(w, {"location": "paris", "date": "Today"})
    assert not args_correct(w, {"location": "Paris"})


def test_answer_segments_follow_schema_order():
    segs = answer_segments("get_weather", {"unit": "celsius", "location": "Paris"})  # dict order doesn't matter
    assert segs == [("fixed", '{"location":'), ("value", ' "Paris'),
                    ("fixed", '", "unit":'), ("value", ' "celsius'), ("fixed", '"}')]
    text = "".join(t for _, t in segs)
    assert json.loads(text) == {"location": "Paris", "unit": "celsius"}
    assert answer_segments(NONE, {}) == []
    assert boundary_text(END, first=True) == "{}"


@pytest.mark.model
def test_training_target_matches_inference_segmentation():
    """Training targets are tokenized segment by segment, exactly as inference builds them.

    (Whole-string tokenization would differ: e.g. ' "(' merges into one token when an expression
    starts with a bracket, a boundary that inference never produces.)
    """
    from transformers import AutoTokenizer

    from toolflash.model import params_turn, target_ids

    tok = AutoTokenizer.from_pretrained(hf_id())
    for ex in generate(300, "train", seed=9):
        ids, is_target = target_ids(tok, TOOL_ORDER, ex.tool, ex.arguments)
        assert is_target[0] and ids[-1] == tok.eos_token_id and is_target[-1]
        if ex.tool == "none":
            assert len(ids) == 2
            continue
        turn = tok(params_turn(tok, ex.tool), add_special_tokens=False)["input_ids"]
        assert ids[1 : 1 + len(turn)] == turn and not any(is_target[1 : 1 + len(turn)])  # code-written context
        segs = answer_segments(ex.tool, ex.arguments)
        assert ids[1 + len(turn) : -1] == [i for _, t in segs for i in tok(t, add_special_tokens=False)["input_ids"]]
        assert all(is_target[1 + len(turn):])


# ---- general schemas (JSON-schema functions, e.g. BFCL) ----------------------------------------------------

FN = {"name": "triangle.area", "description": "Area of a triangle.",
      "parameters": {"type": "dict", "required": ["base", "height"], "properties": {
          "base": {"type": "integer", "description": "Base length."},
          "height": {"type": "float", "description": "Height."},
          "unit": {"type": "string", "enum": ["cm", "m"]},
          "sides": {"type": "array", "items": {"type": "integer"}},
          "exact": {"type": "boolean"}}}}


def test_json_schema_functions_are_normalized():
    from toolflash.schema import from_json_schema, is_quoted, render

    t = from_json_schema(FN)
    kinds = {p: d["kind"] for p, d in t["parameters"].items()}
    assert kinds == {"base": "number", "height": "number", "unit": "enum", "sides": "json", "exact": "boolean"}
    assert [p for p, d in t["parameters"].items() if d["required"]] == ["base", "height"]
    assert is_quoted(t["parameters"]["unit"]) and not is_quoted(t["parameters"]["base"])
    line = render(t)
    assert line.startswith('triangle.area(base: integer, height: float, unit?: "cm"|"m", sides?: array of integer')
    assert "\n   - base: Base length." in line  # parameter descriptions are shown for external functions


def test_builtin_tools_render_exactly_as_before():
    """The trained adapter saw this prompt: the generic renderer must not change it."""
    assert render_tool("calculator") == ("calculator(expression: string): Evaluate an arithmetic expression "
                                         "exactly.")


def test_validate_types():
    from toolflash.schema import from_json_schema, validate

    t = from_json_schema(FN)
    assert validate(t, {"base": 3, "height": 2.5, "unit": "cm", "sides": [1, 2], "exact": True}) == []
    errs = validate(t, {"base": "3", "height": 2, "unit": "km", "exact": "yes"})
    assert "'base' must be a number" in errs and "'exact' must be true or false" in errs
    assert any("one of" in e for e in errs)
    assert "missing required 'height'" in validate(t, {"base": 1})


def test_answer_segments_with_unquoted_values():
    from toolflash.schema import from_json_schema

    t = from_json_schema(FN)
    segs = answer_segments(t, {"base": 3, "unit": "cm", "sides": [3, 4], "height": 2.5})
    text = "".join(x for _, x in segs)
    assert text == '{"base": 3, "height": 2.5, "unit": "cm", "sides": [3, 4]}'
    assert json.loads(text) == {"base": 3, "height": 2.5, "unit": "cm", "sides": [3, 4]}
    # a string value's closing quote opens the next boundary; after a number there is none
    assert boundary_text("unit", False, after_quoted=False) == ', "unit":'   # the model writes ` "` (or ` "#`)
    assert boundary_text(END, False, after_quoted=True) == '"}'


def test_unquoted_values_leave_the_space_to_the_model_and_brackets_to_the_boundary():
    """` -`, ` [`, ` true` carry their own space, and `],` / `]}` are single tokens: the code stops at `":` and
    writes an array's closing bracket together with the next boundary, as the model itself would."""
    from toolflash.schema import from_json_schema

    t = from_json_schema(FN)
    segs = answer_segments(t, {"base": -3, "height": 2.5, "sides": [3, 4]})
    assert segs == [("fixed", '{"base":'), ("value", " -3"), ("fixed", ', "height":'), ("value", " 2.5"),
                    ("fixed", ', "sides":'), ("value", " [3, 4"), ("fixed", "]}")]
    assert json.loads("".join(x for _, x in segs)) == {"base": -3, "height": 2.5, "sides": [3, 4]}


def test_string_end_finds_merged_and_escaped_quotes():
    from toolflash.model import string_end

    assert string_end("Paris", '",') == 0
    assert string_end("Liverpool F", '.",') == 1        # `.",` is one token: the value ends after the dot
    assert string_end("Liverpool F", ".C") is None
    assert string_end("say ", '\\"') is None             # an escaped quote is part of the value
    assert string_end("say \\", '"') is None              # ... also when the backslash came in the previous token
    assert string_end("say \\\\", '"') == 0               # an escaped backslash does not escape the quote


def test_value_end_scanner():
    from toolflash.model import ValueEnd

    def run(pieces):
        e = ValueEnd()
        for i, p in enumerate(pieces):
            ended, part = e.feed(p)
            if ended:
                return i, part
        return None

    assert run(["1", "2", ".", "5", ","]) == (4, "")          # number ends at a comma
    assert run(["[", "3", ",", " 4", "]}"]) == (4, "]")        # comma inside brackets doesn't end; `]` stays
    assert run(['["a', ',b"', ",", "]", "}"]) == (4, "")       # commas inside strings don't count
    assert run([" 7", "\n"]) == (1, "")                        # pretty-printed: newline after the value


def test_answer_complete():
    from toolflash.model import answer_complete

    assert not answer_complete('{"name": "f", "arguments": {"a": 1')
    assert answer_complete('{"name": "f", "arguments": {"a": 1}}')
    assert answer_complete('\n{\n  "a": [1, 2]\n}')
    assert not answer_complete("Sure, let me")


# ---- schema-guided decoder: branch-point choice logic (no model needed) ------------------------------------

class FakeRun:
    """Stands in for _CachedRun: returns logits from a lookup on the tokens pushed so far."""

    def __init__(self, table, vocab=10):
        self.table, self.vocab, self.seq, self.reads = table, vocab, [], 0

    def push(self, ids):
        self.seq += ids

    def logits(self):
        import torch

        self.reads += 1
        lg = torch.full((self.vocab,), -10.0)
        for tok, val in self.table.get(tuple(self.seq), {}).items():
            lg[tok] = val
        return lg


def backend(run):
    from toolflash.model import _CachedBackend

    be = _CachedBackend.__new__(_CachedBackend)
    be.run = run
    return be


def test_choose_walks_the_token_tree():
    # options: [1, 2, 5] / [1, 2, 6] share a prefix and branch at position 2; [3] branches at position 0
    options = [[1, 2, 5], [1, 2, 6], [3]]
    run = FakeRun({(): {1: 2.0, 3: 0.0}, (1, 2): {5: 0.0, 6: 3.0}})
    k, probs = backend(run).choose(options)
    assert k == 1 and run.seq == [1, 2, 6]
    assert run.reads == 2  # only at the two branch points; the shared token 2 needs no decision
    assert abs(sum(probs) - 1) < 1e-6  # the three options form one distribution
    assert probs[1] > probs[0] and probs[2] < 0.15


def test_choose_rejects_prefix_options():
    with pytest.raises(ValueError):
        backend(FakeRun({})).choose([[1, 2], [1, 2, 3]])


def test_bfcl_scoring():
    import sys
    from types import SimpleNamespace

    sys.path.insert(0, "src/scripts")
    from benchmark_bfcl import call_correct

    gold = {"triangle.area": {"base": [5], "height": [2.0, 2], "unit": ["", "cm"], "name": ["New York", "NYC"]}}
    ok = SimpleNamespace(tool="triangle.area", arguments={"base": 5, "height": 2, "name": "new york"})
    assert call_correct(ok, gold)  # int accepted for float; optional unit omitted; strings normalized
    assert not call_correct(SimpleNamespace(tool="triangle.area", arguments={"base": "5", "height": 2,
                                                                                "name": "NYC"}), gold)
    assert not call_correct(SimpleNamespace(tool="triangle.area", arguments={**ok.arguments, "extra": 1}), gold)
    assert not call_correct(SimpleNamespace(tool="other", arguments=ok.arguments), gold)
    assert not call_correct(SimpleNamespace(tool="triangle.area", arguments={"base": 5, "name": "NYC"}), gold)


def test_two_stage_prompt_decision_lists_only_names_and_descriptions():
    from toolflash.model import build_chat, params_turn

    fn = {"name": "calc_density", "description": "Density of a substance.",
          "parameters": {"type": "dict", "required": ["mass"],
                         "properties": {"mass": {"type": "integer", "description": "Mass in kg."},
                                        "unit": {"type": "string", "enum": ["kg/m3", "g/cm3"]}}}}
    listing = build_chat("density?", [fn, "none"])[1]["content"]
    assert "A. calc_density: Density of a substance." in listing
    assert "B. none:" in listing
    assert "mass" not in listing  # parameters are not in the decision prompt
    from transformers import AutoTokenizer

    turn = params_turn(AutoTokenizer.from_pretrained(hf_id()), fn)
    params = json.loads(turn.split("Parameters of calc_density:\n", 1)[1].split("\n\n")[0])
    assert params == {"mass": {"type": "integer", "required": True, "description": "Mass in kg."},
                      "unit": {"type": "string", "required": False, "enum": ["kg/m3", "g/cm3"]}}
    assert turn.startswith("<|im_end|>\n<|im_start|>user\n") and turn.endswith("</think>\n\n")


def test_builtin_tool_definitions_are_stored_in_json():
    from pathlib import Path

    import toolflash.tools as T

    stored = json.loads((Path(T.__file__).with_name("tools.json")).read_text())
    assert set(stored) == {"calculator", "get_weather"} and stored == T.TOOLS


@pytest.mark.parametrize("model", ["Qwen/Qwen3-0.6B", "Qwen/Qwen3.5-0.8B"])
def test_stage_two_turn_comes_from_the_chat_template(model):
    """The stage-2 turn is built from each tokenizer's template; for the Qwen models it is the ChatML turn."""
    from transformers import AutoTokenizer

    from toolflash.model import PARAMS_PROMPT, params_turn
    from toolflash import schema

    spec = schema.from_builtin("calculator")
    msg = PARAMS_PROMPT.format(name="calculator", params=schema.params_json(spec))
    assert params_turn(AutoTokenizer.from_pretrained(model), "calculator") == (
        f"<|im_end|>\n<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_model_selection():
    from toolflash import models

    assert models.hf_id("qwen3-0.6b") == "Qwen/Qwen3-0.6B"
    assert models.hf_id("org/some-model") == "org/some-model"          # any HF id or folder passes through
    assert models.short_name("Qwen/Qwen3.5-0.8B") == "qwen3.5-0.8b"
    assert models.default_adapter("qwen3-0.6b") == "outputs/qwen3-0.6b-lora-tools"
    assert models.adapter_dir("qwen3-0.6b", "bfcl_s") == "outputs/qwen3-0.6b-lora-bfcl_s"
    assert models.short_name("outputs/qwen3-0.6b-lora-bfcl_s") == "qwen3-0.6b-lora-bfcl_s"  # results folder = adapter folder
    assert models.adapter_dir("qwen3-0.6b", "tools", "learned") == "outputs/qwen3-0.6b-lora-tools-learned"


def test_training_example_with_its_own_functions():
    """BFCL-style training examples: their functions in random order, `none` last, gold function's arguments."""
    from transformers import AutoTokenizer

    from toolflash.data import ToolExample
    from toolflash.train import featurize

    tok = AutoTokenizer.from_pretrained(hf_id())
    fns = [{"name": "get_time", "description": "Time in a city.",
            "parameters": {"type": "dict", "required": ["city"], "properties": {"city": {"type": "string"}}}},
           {"name": "add", "description": "Add numbers.",
            "parameters": {"type": "dict", "required": ["a", "b"],
                           "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}}}]
    ids, targets = featurize(tok, ToolExample("2 plus 3?", "add", {"a": 2, "b": 3}, "test", fns), random.Random(0))
    text = tok.decode(ids)
    assert text.index("none:") > max(text.index("add:"), text.index("get_time:"))   # none listed last
    assert '{"a": 2, "b": 3}' in tok.decode([ids[t] for t in targets[1:]])          # arguments are targets
    ids, targets = featurize(tok, ToolExample("hello", "none", {}, "test", fns), random.Random(0))
    assert len(targets) == 2                                                          # letter + end of turn


def test_bfcl_answer_picking():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parents[1] / "src" / "scripts"))
    from build_bfcl_data import pick

    assert pick(["", "x"]) == "x"                       # "" = may be omitted; take the first real value
    assert pick([""]) == ""
    assert pick([{"size": ["large", "L"], "note": [""]}]) == {"size": "large"}
    assert pick([{"temp": 0.5}]) == {"temp": 0.5}       # nested value given directly


def test_learned_prompt_has_no_function_list():
    """Learned mode: the prompt is the instruction and the request only; the model writes the function's name."""
    from transformers import AutoTokenizer

    from toolflash import schema
    from toolflash.model import TOOL_ORDER, build_prompt, learned_options

    tok = AutoTokenizer.from_pretrained(hf_id())
    p = build_prompt(tok, "Weather in Oslo?", list(TOOL_ORDER), learned=True)
    assert "Request: Weather in Oslo?" in p
    assert not any(w in p for w in ("calculator", "get_weather", "Tools:", "Parameters"))
    opts = learned_options(tok, schema.normalize_all(TOOL_ORDER))
    assert tok.decode(opts[0]) == "calculator\n" and tok.decode(opts[2]) == "none<|im_end|>"
    assert len({o[0] for o in opts}) == len(opts)  # the first token already decides: one forward pass


def test_learned_training_target():
    from transformers import AutoTokenizer

    from toolflash.data import ToolExample
    from toolflash.train import featurize

    tok = AutoTokenizer.from_pretrained(hf_id())
    ex = ToolExample("Weather in Oslo tomorrow?", "get_weather", {"location": "Oslo", "date": "tomorrow"})
    ids, targets = featurize(tok, ex, random.Random(0), learned=True)
    assert tok.decode([ids[t] for t in targets]) == 'get_weather\n{"location": "Oslo", "date": "tomorrow"}<|im_end|>'
    assert targets == list(range(targets[0], len(ids)))   # everything after the prompt is a target
    ids, targets = featurize(tok, ToolExample("hi", "none"), random.Random(0), learned=True)
    assert tok.decode([ids[t] for t in targets]) == "none<|im_end|>"


def test_choose_quoted_scores_the_end_of_a_string_as_all_quote_tokens():
    """"Comedy" vs "Comedy-drama": after `Comedy` the model's `",` competes with `-` (not a lone `"`), and the
    closing quote is never fed."""
    import torch

    from toolflash.model import _choose_quoted

    COMEDY, DASH, DRAMA, HORROR, Q_COMMA, Q = 1, 2, 3, 4, 5, 6
    opts = [[COMEDY], [COMEDY, DASH, DRAMA], [HORROR]]
    pushed = []

    # first: Comedy (0.9) vs Horror; then the string ends (`",` 0.5 + `"` 0.1) rather than going on with `-` (0.3)
    steps = iter([[.01, .9, .01, .01, .05, .01, .01], [.05, .01, .3, .02, .02, .5, .1]])

    def logits():
        return torch.log(torch.tensor(next(steps)))

    k, probs = _choose_quoted(opts, logits, pushed.append, torch.tensor([Q_COMMA, Q]))
    assert k == 0 and pushed == [[COMEDY]]             # "Comedy"; the closing quote is not fed
    assert probs[0] > probs[1] and abs(sum(probs) - 1) < 1e-6


def test_string_values_decode_json_escapes():
    from toolflash.schema import from_json_schema, parse_value

    d = from_json_schema({"name": "f", "parameters": {"properties": {"s": {"type": "string"}}}})["parameters"]["s"]
    assert parse_value(d, '{\\"style\\": \\"modern\\"}') == ('{"style": "modern"}', None)
    assert parse_value(d, "a\\nb") == ("a\nb", None)
    assert parse_value(d, " ") == (" ", None)          # a lone space is a valid value, not stripped
    assert parse_value(d, "tab\there") == ("tab\there", None)  # not valid JSON text: kept as written


def test_open_string_picks_among_tokens_starting_with_a_quote():
    import torch

    from toolflash.model import _open_string

    probs = torch.tensor([0.5, 0.2, 0.25, 0.05])  # token 0 (e.g. ` {`) is likelier, but only 1..3 open a string
    tid, p = _open_string(probs, torch.tensor([1, 2, 3]))
    assert tid == 2 and abs(p - 0.25 / 0.5) < 1e-6


def test_cli_and_bfcl_modes_stay_in_sync():
    import sys

    from toolflash.cli import MODE_CHOICES

    sys.path.insert(0, "src/scripts")
    from benchmark_bfcl import BFCL_MODES

    assert MODE_CHOICES == MODES
    assert "learned" not in BFCL_MODES
    assert BFCL_MODES == [m for m in MODES if m != "learned"]


def test_evaluate_handles_empty_examples():
    assert evaluate(None, [], verbose=False) == {"summary": {"n": 0}, "errors": []}
