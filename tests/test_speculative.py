"""Tests for speculative decoding (modes cache+spec and json+spec).

Fast tests use a character-level fake tokenizer and a fake model, so they need no download.
Tests marked `model` check exactness on real models in float32.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from toolflash.models import default_adapter
import torch

from toolflash import schema
from toolflash.model import MAX_DRAFT_TOKENS, ToolCaller, _CachedRun

# ---- fakes ----------------------------------------------------------------------------------------------


class CharTok:
    """One token per character (id = code point), so guesses are easy to read in assertions."""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) for i in ids)


def drafter(min_match: int = 1, max_tokens: int = MAX_DRAFT_TOKENS, min_tokens: int = 1, words: int = 2) -> ToolCaller:
    """A ToolCaller with only what the guessing code needs (no model)."""
    tc = ToolCaller.__new__(ToolCaller)
    tc.tok, tc.min_draft_match, tc.max_draft_tokens, tc.min_draft_tokens = CharTok(), min_match, max_tokens, min_tokens
    tc.max_draft_words = words
    return tc


def draft_text(tc: ToolCaller, value: str, sources: list[str]) -> str:
    return "".join(chr(i) for i in tc._draft([ord(c) for c in value], sources))


def ids(text: str) -> list[int]:
    return [ord(c) for c in text]


VOCAB = 300


class FakeCache:
    """Records every token fed to it, so tests can check exactly what the cache has seen."""

    def __init__(self):
        self.tokens: list[int] = []


class FakeModel:
    """Deterministic "language model": after token t it always predicts (t + 1) % VOCAB."""

    def __init__(self):
        self.calls = 0

    def __call__(self, input_ids, past_key_values=None, use_cache=True, logits_to_keep=1):
        self.calls += 1
        cache = past_key_values if past_key_values is not None else FakeCache()
        toks = input_ids[0].tolist()
        cache.tokens += toks  # in place, like a real cache
        logits = torch.full((len(toks), VOCAB), -10.0)
        for row, t in enumerate(toks):
            logits[row, (t + 1) % VOCAB] = 10.0
        return SimpleNamespace(logits=logits[-logits_to_keep:].unsqueeze(0), past_key_values=cache)


def fake_run(prefix: list[int]) -> _CachedRun:
    run = _CachedRun(FakeModel(), torch.device("cpu"))
    run.push(prefix)
    run.logits()  # prefill
    return run


WEATHER = schema.from_builtin("get_weather")

# ---- guessing values from the query (prompt lookup) -----------------------------------------------------


def test_guess_continues_the_matched_text_from_the_query():
    assert draft_text(drafter(words=1), "Re", ["gonna be chilly in Reykjavik on sunday?"]) == "ykjavik"


def test_guess_length_in_words():
    src = ["hours of the Metropolitan Museum of Art, on Saturday?"]
    assert draft_text(drafter(max_tokens=40, words=1), "Met", src) == "ropolitan"
    assert draft_text(drafter(max_tokens=40, words=2), "Met", src) == "ropolitan Museum"
    assert draft_text(drafter(max_tokens=40, words=9), "Met", src) == "ropolitan Museum of Art"  # never past `,`


def test_guess_is_case_insensitive_and_keeps_source_casing():
    assert draft_text(drafter(), "Li", ["temperature in lisbon?"]) == "sbon"


def test_guess_uses_digits_without_thousands_separators():
    tc = drafter()
    sources = ToolCaller._draft_sources("What is 17.5% of 2,340?", schema.from_builtin("calculator"))
    assert "What is 17.5% of 2340?" in sources
    assert draft_text(tc, "23", sources) == "40"
    assert draft_text(tc, "17", sources) == ".5"


def test_guess_sources_include_the_parameter_format():
    sources = ToolCaller._draft_sources("weather in Oslo in fahrenheit", WEATHER)
    assert "celsius" in sources[-1] and "this weekend" in sources[-1]
    assert draft_text(drafter(), "fahr", sources) == "enheit"


def test_guess_prefers_the_longest_matching_suffix():
    # suffix "a" alone would match "banana" first; the longer suffix "Sa" wins
    assert draft_text(drafter(words=1), "Sa", ["banana", "San Diego"]) == "n"
    assert draft_text(drafter(words=2), "Sa", ["banana", "San Diego"]) == "n Diego"


def test_guess_settings():
    assert draft_text(drafter(min_match=3), "Re", ["Reykjavik"]) == ""  # 2-char suffix is too short
    assert draft_text(drafter(min_match=2), "Re", ["Reykjavik"]) == "ykjavik"
    assert draft_text(drafter(max_tokens=40), "Re", ["Reykjavik is cold"]) == "ykjavik is"  # 2 words: rest + next
    assert draft_text(drafter(max_tokens=3), "Re", ["Reykjavik"]) == "ykj"
    assert draft_text(drafter(min_tokens=2), "Reykjavi", ["Reykjavik"]) == ""  # a 1-token guess isn't worth a check


def test_guess_never_crosses_a_quote_or_newline():
    assert '"' not in draft_text(drafter(), "Pa", ['Paris"}, more text'])
    assert "\n" not in draft_text(drafter(), "Pa", ["Paris\nnext line"])
    assert drafter()._draft([ord("x")], ["no such letter here"]) == []


# ---- guessing the parameter JSON (json+spec) ----------------------------------------------------------------


def json_draft(tc, text: str, tool=WEATHER, sources=()):
    return "".join(chr(i) for i in tc._json_draft(ids(text), tool, list(sources)))


def test_json_guess_first_key_then_joints_in_schema_order():
    tc = drafter(max_tokens=40)
    assert json_draft(tc, '{"') == 'location": "'                      # first (required) key
    assert json_draft(tc, '{"location": "Paris"') == ', "date": "'     # next key in schema order
    assert json_draft(tc, '{"location": "Paris", "date": "today"') == ', "unit": "'
    assert json_draft(tc, '{"location": "Paris", "unit": "celsius"') == "}"   # nothing after unit: close


def test_json_guess_follows_the_models_layout():
    tc = drafter(max_tokens=40)
    assert json_draft(tc, '{\n  "location": "Paris"') == ',\n  "date": "'
    assert json_draft(tc, '{\n  "location": "Paris",') == '\n  "date": "'
    assert json_draft(tc, '{\n  "location": "Paris", "unit": "celsius"') == "\n}"


def test_json_guess_values_from_the_query():
    tc = drafter(max_tokens=40)
    assert json_draft(tc, '{"location": "Reyk', sources=["chilly in Reykjavik on sunday?"]) == "javik on"


def test_json_guess_unquoted_parameters():
    fn = schema.from_json_schema({"name": "area", "parameters": {"required": ["base", "unit"], "properties": {
        "base": {"type": "integer"}, "unit": {"type": "string"}}}})
    tc = drafter(max_tokens=40)
    assert json_draft(tc, '{"', fn) == 'base": '                          # no quote: the value is a number
    assert json_draft(tc, '{"base": 3,', fn) == ' "unit": "'


# ---- verification and rollback ------------------------------------------------------------------------------


def test_verify_accepts_a_correct_guess_in_one_call():
    run = fake_run([10])
    run.push([20])  # pending token; the model will predict 21, 22, 23, ...
    calls = run.model.calls
    rows, n = run.verify([21, 22, 23])
    assert n == 3
    assert run.model.calls == calls + 1  # one call checked three tokens
    assert int(rows[n].argmax()) == 24  # the next prediction comes for free
    assert run.cache.tokens == [10, 20, 21, 22, 23] and run.pending == []
    assert (run.drafted, run.accepted) == (3, 3)


def test_verify_rolls_back_rejected_tokens_without_an_extra_call():
    run = fake_run([10])
    run.push([20])
    rows, n = run.verify([21, 22, 99, 100])  # model would say 23, not 99
    assert n == 2 and int(rows[n].argmax()) == 23
    # the cache is restored; accepted tokens wait to be fed with the next call
    assert run.cache.tokens == [10] and run.pending == [20, 21, 22]
    # the prediction after them is already known: reading it costs no call (e.g. for a decision)
    calls = run.model.calls
    assert int(run.logits().argmax()) == 23 and run.model.calls == calls
    # the next token goes in one call together with the requeued ones; the cache never saw 99/100
    run.push([23])
    assert int(run.logits().argmax()) == 24
    assert run.cache.tokens == [10, 20, 21, 22, 23] and run.model.calls == calls + 1
    assert (run.drafted, run.accepted) == (4, 2)


def test_verify_requires_the_chosen_token_to_be_queued():
    with pytest.raises(ValueError):
        fake_run([10]).verify([11, 12])


def test_verify_with_immediate_rejection_keeps_nothing():
    run = fake_run([10])
    run.push([20])
    rows, n = run.verify([50, 51])
    assert n == 0 and int(rows[0].argmax()) == 21
    assert run.cache.tokens == [10] and run.pending == [20]


# ---- exactness on real models (float32) ---------------------------------------------------------------------

ADAPTER = Path(default_adapter())
needs_adapter = pytest.mark.skipif(not (ADAPTER / "adapter_config.json").exists(),
                                   reason=f"needs a trained adapter at {ADAPTER}")
QUERIES = ["gonna be chilly in Reykjavik on sunday?", "What is 17.5% of 2,340?",
           "temperature in Oslo tomorrow in fahrenheit", "Split $84.60 between 3 people",
           "Find the mean of 1,204, 88.5, 9,310", "Is it windy in São Paulo this weekend?", "hi there"]


@pytest.fixture(scope="module")
def tc_fp32():
    tc = ToolCaller.load(str(ADAPTER))
    tc.model = tc.model.float()  # exact comparisons (bf16 rounds chunked vs one-at-a-time differently)
    return tc


@pytest.mark.model
@needs_adapter
def test_cache_spec_equals_cache_with_fewer_calls(tc_fp32):
    """Same tool, arguments and per-token probabilities as without guessing, in fewer calls."""
    calls_ref = calls_spec = 0
    for q in QUERIES:
        ref, spec = tc_fp32.call(q, mode="cache"), tc_fp32.call(q, mode="cache+spec")
        assert (spec.tool, spec.arguments) == (ref.tool, ref.arguments), q
        assert abs(spec.argument_confidence - ref.argument_confidence) < 1e-3, q
        for name, p in ref.parameters.items():
            assert [t for t, _ in spec.parameters[name].tokens] == [t for t, _ in p.tokens], (q, name)
        calls_ref += ref.stats["forward_calls"]
        calls_spec += spec.stats["forward_calls"]
    assert calls_spec < calls_ref


@pytest.mark.model
@needs_adapter
def test_json_spec_equals_plain_generation_with_fewer_calls(tc_fp32):
    from toolflash.model import TOOL_ORDER

    specs = schema.normalize_all(TOOL_ORDER)
    calls_plain = calls_spec = 0
    for q in QUERIES:
        plain = tc_fp32._call_json_spec(q, specs, speculative=False)
        spec = tc_fp32._call_json_spec(q, specs, speculative=True)
        assert [t for t, _ in spec.tokens] == [t for t, _ in plain.tokens], q
        assert (spec.tool, spec.arguments) == (plain.tool, plain.arguments), q
        calls_plain += plain.stats["forward_calls"]
        calls_spec += spec.stats["forward_calls"]
    assert calls_spec < 0.7 * calls_plain


@pytest.mark.model
@needs_adapter
def test_real_rollback_leaves_cache_as_if_guess_was_never_fed(tc_fp32):
    """After a partially rejected guess, the next predictions must equal a run that never saw it."""
    from toolflash.model import TOOL_ORDER, build_prompt, encode, params_turn

    tc = tc_fp32
    prompt = encode(tc.tok, build_prompt(tc.tok, "gonna be chilly in Reykjavik on sunday?", TOOL_ORDER))
    opening = (prompt + [tc.letter_ids[1]] + encode(tc.tok, params_turn(tc.tok, "get_weather"))
               + encode(tc.tok, '{"location": "'))
    re_, *good = encode(tc.tok, "Reykjavik")  # Re | yk, jav, ik

    spec = _CachedRun(tc.model, tc.device)
    spec.push(opening)
    spec.logits()
    spec.push([re_])  # as in real decoding: the chosen token is queued, then the guess is checked
    rows, n = spec.verify(good[:2] + encode(tc.tok, " London"))  # accept yk, jav; reject the rest
    assert n == 2

    plain = _CachedRun(tc.model, tc.device)
    plain.push(opening + [re_] + good[:2])
    expected = plain.logits()
    assert torch.allclose(torch.softmax(rows[n], -1), torch.softmax(expected, -1), atol=1e-4)
    spec.push([good[2]])  # continue both with "ik"
    plain.push([good[2]])
    assert torch.allclose(torch.softmax(spec.logits(), -1), torch.softmax(plain.logits(), -1), atol=1e-4)
