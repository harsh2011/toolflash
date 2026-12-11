# Tool caller: probabilities and arguments from one model

A single fine-tuned Qwen3.5-0.8B handles each request in two steps:

1. **Chooses the tool.** The first generated token is restricted to the tool letters, and its
   probabilities become the tool distribution.
2. **Fills in the tool's fixed parameters, one by one.** Code writes the JSON skeleton; the model
   only generates each value (stopping at the closing quote) and decides optional parameters, until
   every parameter is decided.

Tools: `calculator` and `get_weather`, plus `none` for when neither fits.

```
prompt ──► Qwen ──► token 1:   "A"                        → calculator 0.98 | get_weather 0.01 | none 0.01
                    value:     {"expression": "2340 * 17.5 / 100"}   ← code writes {"expression": " and "}
                                            └─ model ─┘                  model writes only the value
```

## The prompt and the training target (two stages)

```
[system]    You are a tool-calling model. Pick the tool for the user's request by writing its letter.
            Write nothing else.
[user]      Tools:                                                ← stage 1: names + descriptions only
            A. calculator: Evaluate an arithmetic expression exactly.
            B. get_weather: Get the current weather or forecast for a city.
            C. none: no tool is needed, or no tool fits the request

            Request: What is 17.5% of 2,340?
[assistant] A                                                     ← target (decision, one forward pass)
[user]      Parameters of calculator:                             ← stage 2: code adds only the chosen
            {"expression": {"type": "string", "required": true,      function's parameter JSON (tools.json)
                            "description": "Python-style arithmetic ..."}}

            Write its arguments for the request as one JSON object: {<parameter>: <value>, ...}.
[assistant] {"expression": "2340 * 17.5 / 100"}<|im_end|>         ← target (arguments)
```

The stage-2 turn is written by code (context, not a training target). For `none`, the target is just the letter followed by `<|im_end|>`.

## Schema-guided decoding: the model only produces values (`src/tool_caller/model.py`)

Each tool's parameters are **fixed and known in advance**, so the model never writes JSON
structure. Code writes the skeleton, and the model is asked only for what's actually uncertain.
Decoding continues until **every parameter has been decided**:

```
step                      who decides                        what you get
─────────────────────────────────────────────────────────────────────────────────────────────
tool letter               model, scored over A/B/C           probability per tool
{"location": "            code: required, so forced           -
Paris                     model generates until a " token    value + probability per token
", "date": "   vs  "}     model, scored over the candidates  P(include optional `date`)
tomorrow                  model generates until a " token    value + probability per token
", "unit": "   vs  "}     model, scored                      P(include optional `unit`)
celsius | fahrenheit      model, scored over enum values     probability per allowed value
"}                        code: no parameters left           done
```

| Parameter kind | How it's decided | Guarantee |
|---|---|---|
| **Required** | Key is forced by code; the model can't skip it | Always present |
| **Optional** | At each boundary, the candidates are "next optional param", …, up to the next required param, or "end". The model decides at the token where the candidates branch. | Only known keys, in schema order |
| **Enum** | Each allowed value is scored as a continuation | Always one of the allowed values |
| **Boolean** | `true` vs `false` scored | Always a boolean |
| **String** | Greedy generation until the model emits any token starting with `"` (like `",` or `"}`) | No quotes inside values; length capped |
| **Number, array, object** | Unquoted; greedy generation until a `,` or `}` outside brackets and strings (`ValueEnd`) | Parsed with `json.loads`; an error if it doesn't parse |

Tools can be the built-in ones (`tools.py`) or any JSON-schema function, such as the BFCL format:
`schema.py` normalizes both (`from_json_schema`), renders the decision line and the parameter JSON, and validates arguments.

**Why a quote token ends a value:** Qwen's tokenizer splits JSON at the quotes
(`' "'` · `Paris` · `'",'`). A value's tokens don't start with `"`, and the token that closes a
value always does. So when the model emits a `"`-token, it's saying "this value is complete". The
probability mass on all `"`-tokens at that step is the probability that the value ends there, and
it's included in the value's confidence.

**Why training tokenizes segment by segment:** if you tokenized the whole JSON string at once, a value
starting with `(` would merge into ` "(` (about 5% of calculator examples). At inference the code
writes ` "` and the model writes `(`, a boundary the model would never have seen in training.
`target_ids()` tokenizes each skeleton piece and each value **separately**, so training and inference
see identical tokens.

### Outputs

```json
{
  "tool": "get_weather",
  "tool_probabilities": {"calculator": 0.0, "get_weather": 1.0, "none": 0.0},
  "arguments": {"location": "Reykjavik", "date": "sunday"},
  "parameters": {
    "location": {"value": "Reykjavik", "confidence": 0.97, "included_probability": 1.0},
    "date":     {"value": "sunday",    "confidence": 0.96, "included_probability": 1.0}
  },
  "skipped_optional": {"unit": 0.01},
  "argument_confidence": 0.93
}
```

The confidences tell you different things:

- **`tool_confidence` low:** unsure *which tool*. Ask the user, or escalate to a bigger model.
- **A parameter's `confidence` low:** unsure of *that value*. Run with `--tokens` to see which token.
- **`included_probability` / `skipped_optional` near 0.5:** unsure whether the user *specified* that
  optional parameter.
- **`argument_confidence`:** the product of every decision after the tool choice.

### Decoding modes

`ToolCaller.call(..., mode=...)` (CLI: `--mode`) has five approaches:

| Mode | Function decision | Parameter JSON |
|---|---|---|
| `full-json` | generated: the model writes `{"name": ..., "arguments": {...}}` (HF `generate`) | generated, one token per call |
| `multipass` | scored over the tool letters | code writes the structure; each step is a fresh pass from position 0 |
| `cache` | scored over the tool letters | same as multipass, with one cache per request and decisions where options branch |
| `cache+spec` (default) | scored over the tool letters | same as cache; values guessed from the query and checked several tokens per call |
| `json+spec` | scored over the tool letters | the model writes the JSON (code writes only `{`); structure guessed from the parameter format, values from the query |

`multipass`, `cache` and `cache+spec` give the same function and arguments; `json+spec` gives exactly the tokens of
plain greedy generation (in float32; see the README for bfloat16). Benchmarks and walkthroughs are in the README.

## Training (`src/tool_caller/train.py`)

- **Loss:** cross-entropy over *all answer tokens* (letter + JSON + end-of-turn), not just the letter.
  The LM head runs only at those positions, to save memory.
- **Tool order is shuffled every epoch,** so the letter for `calculator` changes. The model has to
  read the tool list, which prevents position bias.
- **LoRA** on all attention (full + Gated DeltaNet linear attention) and MLP projections, about 10M
  trainable parameters (1.3%).

## Data (`src/tool_caller/data.py`)

| Tool | How it's generated | Gold arguments |
|---|---|---|
| `calculator` | 13 kinds of request (percent, tip, discount, average, split a bill, powers, …) from random numbers, sometimes written with commas ("2,340") | Exact expression, e.g. `2340 * 17.5 / 100` |
| `get_weather` | 15 templates × 40 cities × date phrases × optional unit | `{"location", "date"?, "unit"?}`, with dates normalized ("on Friday" → `friday`) |
| `none` | Chit-chat, general knowledge, and **decoys** that mention weather or numbers but don't need a tool ("What causes thunderstorms?") or ask for unsupported actions ("Book a flight") | `{}` |

Generalization checks built into eval:

- every 5th template is **eval-only**
- 8 cities are **never seen in training**, which tests whether the model copies names rather than memorizing them
- calculator answers are scored by **running the expression**, so `17.5/100*2340` counts as correct

## Metrics (`src/tool_caller/evaluate.py`)

| Metric | Meaning |
|---|---|
| `tool_accuracy` | Correct tool chosen |
| `full_call_accuracy` | Correct tool **and** correct arguments |
| `valid_rate` | Output parsed and passed schema checks |
| `tool_ece` | Calibration of the tool probability |
| `<tool>_args_acc` | Argument accuracy when the tool was right |
| `weather_unseen_city_acc` | Full-call accuracy on cities never seen in training |

## Commands

```bash
uv run tool-caller build-data                                   # data/{train,eval}.jsonl
uv run tool-caller call "What is 17.5% of 2,340?" --model Qwen/Qwen3.5-0.8B   # untrained baseline
uv run tool-caller train --config configs/smoke.yaml   # short run
uv run tool-caller train --config configs/train.yaml   # full run -> outputs/tool-caller-lora
uv run tool-caller eval  --model outputs/tool-caller-lora --report outputs/report.json
uv run tool-caller call "will it rain in Oslo tomorrow?" --execute --tokens
```

```python
from tool_caller import ToolCaller

tc = ToolCaller.load("outputs/tool-caller-lora")
c = tc.call("Split $84.60 between 3 people", execute_tool=True)
c.tool, c.tool_probabilities, c.arguments, c.argument_confidence, c.result
# 'calculator', {...: 0.99...}, {'expression': '84.6 / 3'}, 0.97, {'result': 28.2}
```

## Adding a tool

1. Add its spec to `TOOLS` in `src/tool_caller/tools.py`, plus a branch in `execute()`.
2. Add a generator with gold arguments in `src/tool_caller/data.py` and include it in `MIX` and `MAKERS`.
3. Rebuild the data and retrain. Up to 25 tools fit in the A–Z letters, with one letter kept for `none`.

## Limitations and next steps

- **Only string and enum parameters are supported.** Numbers and booleans would need their own value
  rules, such as restricting tokens to digits.
- **Values are decoded greedily.** Beam search over a value would find more probable values.
- **There's no `clarify` option.** "What's the weather?" with no city can't be filled in. Add a
  `clarify` option alongside `none`.
- **Single calls only.** Multi-step requests, such as converting the weather to a calculation, need an
  agent loop around this model.
