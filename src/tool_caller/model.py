"""ToolCaller: choose a tool, then fill its fixed parameters one by one (schema-guided decoding).

The tool's parameters are fixed, so the model never writes JSON structure. Code writes the
skeleton, and the model only produces what is actually uncertain:

    step                      who decides                     output
    ─────────────────────────────────────────────────────────────────────────────────────────
    tool                      model, scored over letters      probability per tool
    {"location": "            code (required, forced)         -
    Paris                     model, generated until "        value + probability per token
    ", "date": "  vs  "}      model, scored over candidates   probability of including `date`
    tomorrow                  model, generated until "        value + probability per token
    ", "unit": "  vs  "}      model, scored                   probability of including `unit`
    celsius | fahrenheit      model, scored over enum values  probability per allowed value
    "}                        code (no parameters left)       -

Decoding ends when every parameter has been decided. The result is always well-formed JSON with
only known keys, every required key present, and enum values from their allowed set.

Training uses exactly the same segmentation (`answer_segments`), with each segment tokenized
separately, so token boundaries at inference match what the model saw in training.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
from transformers import StoppingCriteria, StoppingCriteriaList

from .common import DEFAULT_BASE_MODEL, LETTERS, answer_logits, letter_token_ids, load_model, pad_batch
from .tools import NONE, TOOLS, execute, render_tool, validate_args

TOOL_ORDER = [*TOOLS, NONE]  # default option order at inference
END = "<end>"
MAX_VALUE_TOKENS = 48

SYSTEM_PROMPT = (
    "You are a tool-calling model. Pick the tool for the user's request by writing its letter. "
    "If that tool takes arguments, write them on the next line as one JSON object. Write nothing else."
)


# ---- prompt and segmentation (shared by training and inference) ---------------------------------------

def build_chat(query: str, tools: list[str]) -> list[dict[str, str]]:
    listing = "\n".join(f"{LETTERS[i]}. {render_tool(t)}" for i, t in enumerate(tools))
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Tools:\n{listing}\n\nRequest: {query}"}]


def build_prompt(tok, query: str, tools: list[str]) -> str:
    chat = build_chat(query, tools)
    try:
        return tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)


def param_names(tool: str) -> list[str]:
    return [] if tool == NONE else list(TOOLS[tool]["parameters"])


def boundary_text(param: str, first: bool) -> str:
    """Skeleton text that opens `param` (or closes the object when param is END)."""
    if param == END:
        return "\n{}" if first else '"}'
    return ('\n{"' if first else '", "') + param + '": "'


def answer_segments(tool: str, args: dict) -> list[tuple[str, str]]:
    """The answer after the tool letter as ("fixed" | "value", text) segments, in schema order."""
    if tool == NONE:
        return []
    segs, first = [], True
    for p in param_names(tool):
        if p in args:
            segs += [("fixed", boundary_text(p, first)), ("value", str(args[p]))]
            first = False
    return segs + [("fixed", boundary_text(END, first))]


def encode(tok, text: str) -> list[int]:
    return tok(text, add_special_tokens=False)["input_ids"]


def target_ids(tok, tools: list[str], tool: str, args: dict) -> list[int]:
    """Training target: letter, then each segment tokenized on its own, then end-of-turn."""
    ids = [letter_token_ids(tok)[tools.index(tool)]]
    for _, text in answer_segments(tool, args):
        ids += encode(tok, text)
    return ids + [tok.eos_token_id]


# ---- result types --------------------------------------------------------------------------------------

@dataclass
class ParamResult:
    value: str
    confidence: float  # P(value tokens) x P(value ends here), or P(enum value)
    included_probability: float = 1.0  # < 1 only for optional parameters the model chose to include
    tokens: list[tuple[str, float]] = field(default_factory=list)


@dataclass
class ToolCall:
    tool: str
    tool_probabilities: dict[str, float]
    arguments: dict[str, Any] | None
    parameters: dict[str, ParamResult] = field(default_factory=dict)
    skipped_optional: dict[str, float] = field(default_factory=dict)  # param -> P(include) when skipped
    argument_confidence: float = 1.0  # product of every model decision after the tool choice
    valid: bool = True
    errors: list[str] = field(default_factory=list)
    result: Any = None

    @property
    def tool_confidence(self) -> float:
        return self.tool_probabilities[self.tool]

    @property
    def raw_arguments(self) -> str:
        return json.dumps(self.arguments, ensure_ascii=False)

    def to_dict(self, tokens: bool = False) -> dict:
        d = asdict(self)
        d["tool_confidence"] = round(self.tool_confidence, 6)
        if not tokens:
            for p in d["parameters"].values():
                p.pop("tokens")
        return d


class StopOnTokens(StoppingCriteria):
    def __init__(self, stop_ids: set[int]):
        self.stop_ids = stop_ids

    def __call__(self, input_ids, scores, **kwargs):
        return torch.tensor([input_ids[0, -1].item() in self.stop_ids], device=input_ids.device)


# ---- the model -----------------------------------------------------------------------------------------

class ToolCaller:
    def __init__(self, model, tok):
        self.model, self.tok = model.eval(), tok
        self.letter_ids = letter_token_ids(tok)
        # A value ends when the model emits any token starting with a quote (e.g. `",` or `"}`).
        vocab = tok.convert_ids_to_tokens(list(range(len(tok))))
        self.quote_ids = {i for i, t in enumerate(vocab) if t and t.startswith('"')}
        self.quote_idx = torch.tensor(sorted(self.quote_ids))
        self.stop_ids = self.quote_ids | {tok.eos_token_id}

    @classmethod
    def load(cls, path: str | Path = DEFAULT_BASE_MODEL, device: str | None = None) -> "ToolCaller":
        return cls(*load_model(path, device))

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def _next_logits(self, ids: list[int]) -> torch.Tensor:
        t = torch.tensor([ids], device=self.device)
        return answer_logits(self.model, t, torch.ones_like(t))[0].float()

    def _score_continuations(self, ids: list[int], conts: list[list[int]]) -> torch.Tensor:
        """Softmax over candidates of log P(continuation | ids), from one batched forward pass."""
        if len(conts) == 1:
            return torch.ones(1)
        seqs = [ids + c for c in conts]
        x, mask = pad_batch(seqs, self.tok.pad_token_id)
        x, mask = x.to(self.device), mask.to(self.device)
        base = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
        hidden = base.model(input_ids=x, attention_mask=mask).last_hidden_state
        scores = []
        for b, c in enumerate(conts):
            pos = torch.arange(len(ids) - 1, len(ids) - 1 + len(c), device=self.device)  # positions predicting c
            logp = torch.log_softmax(base.lm_head(hidden[b, pos]).float(), dim=-1)
            scores.append(logp[torch.arange(len(c)), torch.tensor(c, device=self.device)].sum())
        return torch.softmax(torch.stack(scores), dim=0).cpu()

    def _generate_value(self, ids: list[int]) -> tuple[list[int], list[tuple[str, float]], float]:
        """Generate value tokens until a quote-starting token. Returns (value ids, token probs, P(value))."""
        x = torch.tensor([ids], device=self.device)
        out = self.model.generate(
            input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=MAX_VALUE_TOKENS + 1, do_sample=False,
            stopping_criteria=StoppingCriteriaList([StopOnTokens(self.stop_ids)]),
            output_logits=True, return_dict_in_generate=True,
            pad_token_id=self.tok.pad_token_id, temperature=None, top_p=None, top_k=None,
        )
        gen = out.sequences[0, len(ids):].tolist()
        value_ids, token_probs, logp = [], [], 0.0
        for step, tid in enumerate(gen):
            probs = torch.softmax(out.logits[step][0].float(), dim=-1)
            if tid in self.stop_ids:
                logp += math.log(max(probs[self.quote_idx.to(probs.device)].sum().item(), 1e-12))  # P(value ends here)
                break
            value_ids.append(tid)
            token_probs.append((self.tok.decode([tid]), round(probs[tid].item(), 6)))
            logp += math.log(max(probs[tid].item(), 1e-12))
        else:
            logp = float("-inf")  # never closed: ran out of tokens
        return value_ids, token_probs, math.exp(logp)

    @torch.no_grad()
    def call(self, query: str, tools: list[str] | None = None, execute_tool: bool = False) -> ToolCall:
        tools = tools or TOOL_ORDER
        ids = encode(self.tok, build_prompt(self.tok, query, tools))

        # 1) Tool choice: one forward pass, softmax over the letters in use.
        allowed = self.letter_ids[: len(tools)]
        tool_p = torch.softmax(self._next_logits(ids)[allowed], dim=-1)
        tool_probs = {t: round(p, 6) for t, p in zip(tools, tool_p.tolist())}
        tool = tools[int(tool_p.argmax())]
        ids = ids + [allowed[tools.index(tool)]]
        call = ToolCall(tool=tool, tool_probabilities=tool_probs, arguments={})
        if tool == NONE:
            return call

        # 2) Fill parameters in schema order until every one is decided.
        spec = TOOLS[tool]["parameters"]
        names = param_names(tool)
        i, first, conf, errors = 0, True, 1.0, []
        while True:
            # Boundary: which parameter comes next (or end)? Optional ones may be skipped;
            # the first required one can't be, so candidates stop there.
            cands = []
            for p in names[i:]:
                cands.append(p)
                if spec[p]["required"]:
                    break
            else:
                cands.append(END)
            probs = self._score_continuations(ids, [encode(self.tok, boundary_text(c, first)) for c in cands])
            choice = cands[int(probs.argmax())]
            p_choice = float(probs.max())
            conf *= p_choice
            for c, pc in zip(cands, probs.tolist()):  # optional params passed over at this boundary
                if c not in (END, choice) and (choice == END or names.index(c) < names.index(choice)):
                    call.skipped_optional[c] = round(pc, 6)  # how likely the model thought including it was
            ids = ids + encode(self.tok, boundary_text(choice, first))
            if choice == END:
                break
            first = False
            i = names.index(choice) + 1

            # Value: enum -> scored over allowed values; free text -> generated until a quote.
            if "enum" in spec[choice]:
                options = spec[choice]["enum"]
                vp = self._score_continuations(ids, [encode(self.tok, o) for o in options])
                value, v_conf, tokens = options[int(vp.argmax())], float(vp.max()), []
                ids = ids + encode(self.tok, value)
            else:
                v_ids, tokens, v_conf = self._generate_value(ids)
                value = self.tok.decode(v_ids).strip()
                ids = ids + v_ids
                if v_conf == 0.0:
                    errors.append(f"value for '{choice}' did not terminate")
            conf *= v_conf
            call.arguments[choice] = value
            call.parameters[choice] = ParamResult(value=value, confidence=round(v_conf, 6),
                                                  included_probability=round(p_choice, 6), tokens=tokens)

        call.argument_confidence = round(conf, 6)
        call.errors = errors + validate_args(tool, call.arguments)
        call.valid = not call.errors
        if execute_tool and call.valid:
            try:
                call.result = execute(tool, call.arguments)
            except Exception as e:  # noqa: BLE001 - surface tool failures in the result
                call.result = {"error": str(e)}
        return call
