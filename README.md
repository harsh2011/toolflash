# toolflash

Function calling with a small model, **[Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)** by default: for each
request, **decide which function to call** (or none), then **produce its parameters** as JSON. The repo compares
ways to do that on the public **Berkeley Function Calling Leaderboard (BFCL)**, untrained (LoRA fine-tuning
is supported, see [7. Run it](#7-run-it); no fine-tuned results are reported). Qwen3.5 sizes 0.8B, 2B, 4B, 9B and 27B are
compared in [5. Results by model size](#5-results-by-model-size).

The idea behind the two-stage prompt: **keep the input small**. The model first picks a function from a list of
names and descriptions only. Then it reads **only the chosen function's parameter JSON** and writes the values. A
model fine-tuned on a specific set of functions can do both steps reliably with that small input.

```
"What is the density of a substance with a mass of 45 kg and a volume of 15 m³?"
functions: mix_paint_color, calculate_density, none

stage 1  A. mix_paint_color: …   B. calculate_density: …   C. none: …     → B   (one forward pass)
stage 2  parameters of calculate_density only                              → {"mass": 45, "volume": 15}
```

The base model is a setting, not hard-coded: see [7.1 Choosing the base model](#71-choosing-the-base-model).

## 1. Approaches and prompts

### 1.1 Approaches

| Approach | Function decision | Parameter JSON |
|---|---|---|
| `full-json` | model writes the function name | model writes all of it |
| `full+spec` | model writes the function name | model writes all of it; name, structure and values guessed and checked several tokens per call |
| `multipass` | letter scored, two-stage prompt | code writes structure, model fills values; fresh pass per step |
| `cache` | letter scored, two-stage prompt | same as multipass, one cache: only new tokens |
| `cache+spec` | letter scored, two-stage prompt | same as cache + values guessed from the query |
| `json+spec` | letter scored, two-stage prompt | model writes the JSON; structure and values guessed |

### 1.2 What the prompts look like

Request `multiple_107`: *"What is the density of a substance with a mass of 45 kg and a volume of 15 m³?"*, with 2 functions plus `none`. Exact text as the model receives it (`Qwen/Qwen3.5-0.8B` chat template):

**One stage: 270 tokens** (the earlier format). Every function with its full signature, then one line per parameter description; the model answers with a letter and, on the next line, the arguments. Every function's parameters are read, although only one function is used.

```
<|im_start|>system
You are a tool-calling model. Pick the tool for the user's request by writing its letter. If that tool takes arguments, write them on the next line as one JSON object. Write nothing else.<|im_end|>
<|im_start|>user
Tools:
A. mix_paint_color(color1: string, color2: string, lightness?: integer): Combine two primary paint colors and adjust the resulting color's lightness level.
   - color1: The first primary color to be mixed.
   - color2: The second primary color to be mixed.
   - lightness: The desired lightness level of the resulting color in percentage. The default level is set to 50%.
B. calculate_density(mass: integer, volume: integer, unit?: string): Calculate the density of a substance based on its mass and volume.
   - mass: The mass of the substance in kilograms.
   - volume: The volume of the substance in cubic meters.
   - unit: The unit of density. Default is kg/m³
C. none: no tool is needed, or no tool fits the request

Request: What is the density of a substance with a mass of 45 kg and a volume of 15 m³?<|im_end|>
<|im_start|>assistant
<think>

</think>
```

**Two stage, step 1, decision: 129 tokens.** Only each function's name and description. The next token is the letter; one forward pass gives every function's probability. `none` is always last; if it wins, the answer ends here.

```
<|im_start|>system
You are a tool-calling model. Pick the tool for the user's request by writing its letter. Write nothing else.<|im_end|>
<|im_start|>user
Tools:
A. mix_paint_color: Combine two primary paint colors and adjust the resulting color's lightness level.
B. calculate_density: Calculate the density of a substance based on its mass and volume.
C. none: no tool is needed, or no tool fits the request

Request: What is the density of a substance with a mass of 45 kg and a volume of 15 m³?<|im_end|>
<|im_start|>assistant
<think>

</think>
```

**Two stage, step 2, parameters: 125 tokens**, added only after a function is chosen (here `B`, `calculate_density`). A new turn appended to the same conversation, so the cache of step 1 is kept and the question isn't processed again. It holds only the chosen function's parameter JSON, keyed by parameter name (type, required, description, and enum and default when present), taken from the function's stored definition. The model then writes the arguments.

```
B<|im_end|>
<|im_start|>user
Parameters of calculate_density:
{"mass": {"type": "integer", "required": true, "description": "The mass of the substance in kilograms."}, "volume": {"type": "integer", "required": true, "description": "The volume of the substance in cubic meters."}, "unit": {"type": "string", "required": false, "description": "The unit of density. Default is kg/m³"}}

Write its arguments for the request as one JSON object: {<parameter>: <value>, ...}.<|im_end|>
<|im_start|>assistant
<think>

</think>
```

Total for this request: one stage 270 tokens; two stage 129 + 125 = 254 tokens, of which the decision step reads 129 (52% less than one stage). The saving grows with the number of functions, since step 1 lists them briefly and step 2 shows only one. For a request with a single short function, the two stages together can be longer than one stage, because the parameter JSON is wordier than a one-line signature.

## 2. Prompt size: one stage vs two stage (Qwen3.5-9B)

Median tokens per request over the 100 quick-check requests, counted with the Qwen3.5-9B tokenizer (the whole
Qwen3.5 family shares it, so the counts are the same for 0.8B to 27B). *One stage* = every function's full
signature and parameter descriptions in one prompt (what `full-json` reads). *Two stage* = decision prompt with
names and descriptions only, then the chosen function's parameter JSON (added only when a function is chosen).

| Tokenizer | One stage | Two stage: decision | Two stage: parameters | Two stage: total | Decision prompt vs one stage |
|---|---|---|---|---|---|
| qwen3.5-9b | 213.5 (121–491) | 109 (87–195) | 131 | 159.5 | 49% smaller |

### 2.1 Prompt tokens actually read per request (9B)

Measured from the 9B benchmark run: mean tokens per request over the 100 quick-check requests, prompts only (not
the tokens the model writes). Step 2 is added only when the model picks a function (55 of 100 requests: the 50
`multiple` requests plus 5 of the 50 `irrelevance` ones it answered with a call).

| Approach | Decision prompt | Function chosen (step 2 added) | Parameter prompt (mean, 0 when declined) | Total prompt |
|---|---|---|---|---|
| `full-json`, `full+spec` (one prompt, all signatures) | 262 | – | – | 262 |
| `cache+spec`, `json+spec` (two stage) | 118 | 55 of 100 | 73 | 191 |

Two stage reads 27% fewer prompt tokens than `full-json` on this set, mainly because it never reads parameter
JSON for the 45 requests it declines.

## 3. Benchmark: all approaches on Qwen3.5-9B

Untrained Qwen3.5-9B (float32, 2× NVIDIA L4), the 100 BFCL quick-check requests (50 `multiple`, 50
`irrelevance`), every approach (`src/scripts/benchmark_bfcl.py --quick-check --model qwen3.5-9b`, with
`TOOL_CALLER_DEVICE_MAP=auto`):

| Approach | Right function (multiple) | Fully correct call (multiple) | Valid output (multiple) | Declines correctly (irrelevance) | Time per request (median) | Model calls | Positions | Guessed tokens accepted |
|---|---|---|---|---|---|---|---|---|
| `full-json` | 100% | 88% | 100% | 88% | 3.614 s | 23.9 | 284 | – |
| `full+spec` | 100% | 88% | 100% | 88% | 1.460 s | 7.0 | 297 | 1680 / 2179 (77%) |
| `multipass` | 100% | 86% | 100% | 90% | 2.203 s | 8.1 | 785 | – |
| `cache` | 100% | 86% | 100% | 90% | 1.302 s | 7.7 | 203 | – |
| `cache+spec` | 100% | 86% | 100% | 90% | 0.962 s | 4.8 | 211 | 294 / 631 (47%) |
| `json+spec` | 100% | 86% | 100% | 90% | 1.024 s | 5.1 | 230 | 715 / 1111 (64%) |

`multipass`, `cache` and `cache+spec` give identical answers; `cache` processes 4× fewer positions than
`multipass` (203 vs 785) and takes 40% less time (1.30 s vs 2.20 s). The comparison below is between the four
that differ in how the call is written: `full-json`, `full+spec`, `cache+spec` and `json+spec`.

### 3.1 `full-json` vs `full+spec` vs `cache+spec` vs `json+spec` on 9B

| | `full-json` | `full+spec` | `cache+spec` | `json+spec` |
|---|---|---|---|---|
| Prompt | one stage, all signatures | one stage, all signatures | two stage | two stage |
| Who writes the call | model writes everything, one token per call | model writes everything; guesses checked several tokens per call | code writes the structure, model writes each value | model writes the JSON; structure and values are only guessed, then checked |
| Right function | 50/50 | 50/50 | 50/50 | 50/50 |
| Fully correct (50 `multiple`) | **44** | **44** | 43 | 43 |
| Declines correctly (50 `irrelevance`) | 44 | 44 | **45** | **45** |
| **Correct overall (100)** | **88** | **88** | **88** | **88** |
| Time per request, median | 3.61 s | 1.46 s | **0.96 s** | 1.02 s |
| Median on `multiple` / `irrelevance` | 5.00 s / 1.72 s | 1.97 s / 0.82 s | 1.52 s / 0.27 s | 1.56 s / 0.27 s |
| Model calls per request | 23.9 | 7.0 | **4.8** | 5.1 |
| Valid output | 100% | 100% | 100% | 100% |

**Which works better on 9B: `cache+spec`.** All four reach 88 of 100 correct (43 vs 44 fully correct calls is one
request), and `cache+spec` is the fastest: 3.8× faster than `full-json`, 1.5× faster than `full+spec`, 6% faster
than `json+spec`, with a fifth of `full-json`'s model calls. Before the array fix described in
[3.2](#32-how-cachespec-was-fixed) it was 4 points behind (84). The full run in
[3.3](#33-full-bfcl-v3-on-qwen35-9b-compared-with-published-models) (3,183 requests) confirms it: `cache+spec` and
`json+spec` score the same (83.3 on the Python mean, `full-json` 83.6), and `cache+spec` is the fastest there too.

- **`full-json` is accurate but slow.** The model writes the function name and all arguments token by token
  (23.9 calls, 3.6 s; 5 s on `multiple`). Nothing is cached or guessed.
- **`full+spec` is `full-json` made 2.5× faster at no cost in accuracy.** It gives the **identical text on all 100
  requests** (same calls, same errors), because every guess is checked against the model's own greedy choice.
  77% of the guessed tokens are accepted (function name, keys, brace, values from the query), so 24 tokens are
  written in 7 calls (1.46 s vs 3.61 s). It still reads the one-stage prompt (262 tokens against 191 for two stage). Use it when you want `full-json`'s exact behaviour (one prompt, no
  letters, no 25-function limit) but faster.
- **`cache+spec` is the fastest and as accurate as `json+spec`**, here and on the full run. The code writes the
  keys and punctuation, the model writes only the values, and the function is one scored forward pass. It needs
  the fewest model calls (4.8), and its output always fits the schema (code-written structure).
- **`json+spec` keeps the model in control of the JSON layout and speeds it up by guessing.** 64% of its guessed
  tokens are accepted (`cache+spec`: 47%), so the model writes 11 tokens in 5 calls instead of 24 in 24. It is
  faster than `full+spec` because the function decision is one scored forward pass (a letter) instead of
  writing `{"name": "calculate_density", "arguments": {` token by token, and the prompt is shorter.
- **Where the two-stage approaches lose:** `multiple_10` (column names `email_addresses` instead of `email`, which
  `full-json` got right) and `multiple_190` (`"single room"` instead of `"single"`, which `full-json` got right).
  They beat `full-json` on `multiple_175` (`"women"` vs `"woman"`).
- With 50 requests per category one request is 2 points; the approaches differ by 1 to 5 requests.

### 3.2 How `cache+spec` was fixed

In `cache+spec` the code writes the JSON structure (keys, `":`, commas, braces) and the model writes only the
values. Every bug found had the same cause: **the point where the code stops and the model starts fell inside a
token the model writes as one piece.** The model then sees text it would never have written itself, and its next
choice is skewed. Qwen3.5's tokenizer merges a space or quote with what follows (` [`, ` -`, ` true`, ` "#`) and with
what precedes (`],`, `]}`, `.",`). `json+spec` never had these problems, because there the model writes the
punctuation itself. (The causes below come from the tokenizer and from what each fix changed, not from tracing the
model's internals.)

| # | Problem | Example (9B) | Fix |
|---|---|---|---|
| 1 | Arrays written as a scalar: the code wrote `": ` ending in a bare space token, but the model writes ` [` as one token | `multiple_3`: `{"pointA": 3, "pointB": 1}` instead of `[3, 4]`, `[1, 2]` | The code stops at `":`; the model writes the space together with the value |
| 2 | Parameters after an array dropped: the code fed a lone `]`, which the model only ever writes as `],` or `]}`, so it read as "the call ends" | an optional parameter after an array, kept with p ≈ 0.001 | The token that ends a value is not fed; its `]` is scored with what follows (`], "unit":` against `]}`): p ≈ 0.9 |
| 3 | Negative numbers lost their sign: ` -` is one token | `b: 11` for −11 | As 1, for every value |
| 4 | The end of a string missed: `.",` is one token, and the code looked for a lone `"` | `"Liverpool F.C.\", \"include_stats"` | A string ends at the first unescaped `"` anywhere in a token |
| 5 | String enums with a shared prefix (`Comedy` / `Comedy-drama`): the code fed a lone `"` | `live_multiple_310`: `cast` dropped (p 0.0005) | Options are scored as a tree; "the string ends here" is the sum over all tokens starting with `"`; the closing quote is never fed. `cast` kept with p 0.9999 |
| 6 | Strict schema order: an optional parameter the model passed over could not come back, so its value went into the wrong key | `"red"` written into `brand` | The code offers every unwritten parameter, in schema order, up to and including the first required one |
| 7 | Strings starting with punctuation impossible: ` "#`, ` "/`, ` "(`, ` "$` are single tokens, but the code wrote ` "` | `#123`, `/foo/bar`, `~/data` | The model writes the opening quote, restricted to tokens that start with ` "` |
| 8 | Escapes kept raw; a value of one space stripped to empty | `{\"a\": 1}` | String values are JSON-decoded and not stripped |
| 9 | Long arrays cut off | 64-token value limit | Raised to 160 |

**Speed is unchanged.** The opening ` "` and the space before a number are guessed and checked in the model call
that is made anyway, and fix 6 offers a choice only where the model could actually choose. On the 4B quick check
`cache+spec` uses 5.0 model calls before and after; on 9B 4.8 calls and 0.96 s. `multipass`, `cache` and `cache+spec`
still give identical answers (model tests at every size). Fixes 1, 3 and 7 also change the training format
(`answer_segments`), so adapters must be trained with this version.

**Each step on the full run** (Qwen3.5-9B, bf16, fully correct %; [3.3](#33-full-bfcl-v3-on-qwen35-9b-compared-with-published-models)):

| `cache+spec` version | simple | java | javascript | multiple | live_simple | live_multiple | irrelevance | live_irrelevance |
|---|---|---|---|---|---|---|---|---|
| fix 1 only | 87.8 | – | – | 86.0 | 66.7 | 67.1 | 90.8 | – |
| + fixes 2–4 | 92.0 | 71.0 | 74.0 | 90.0 | 70.5 | 69.0 | 90.8 | 70.2 |
| + fixes 5, 6, 9 | 92.0 | 71.0 | 74.0 | 90.0 | 74.8 | 75.9 | 90.8 | 70.2 |
| **+ fixes 7, 8 (current)** | **92.2** | **72.0** | **76.0** | **90.0** | **74.8** | **76.1** | **90.8** | **70.2** |
| `json+spec`, for reference | 92.2 | 72.0 | 76.0 | 90.0 | 74.4 | 76.6 | 90.8 | 70.2 |

Calls with the right function but wrong arguments, over the 1,911 `simple`, `multiple`, `live_simple` and
`live_multiple` requests:

| | Wrong calls | Closing quote leaked into a value | Required parameter missing | Wrong value |
|---|---|---|---|---|
| `cache+spec`, fix 1 only | 421 | 18 | 139 | 264 |
| `cache+spec`, current | **280** | 1 | 33 | 246 |
| `json+spec` | 275 | 0 | 37 | 238 |

`cache+spec` is now level with `json+spec`: the same score on six categories and within 0.5 points on the two
live AST ones. Most remaining wrong values are shared with `json+spec` and `full-json`: city formats (`"Campbell"`
vs `"Campbell, CA"`), a year guessed when the request has none, and similar choices of the model, not of the
mechanism. The remaining gap to `full-json` is in the function decision, which `cache+spec` and `json+spec` share
(see 3.3).

### 3.3 Full BFCL v3 on Qwen3.5-9B, compared with published models

The tables above use a 100-request quick check. This is the **full run**: every BFCL v3 category that asks for a
single call, **3,183 requests**, run through four approaches on Qwen3.5-9B (untrained, bf16, one L4 per process).

| Category | Requests | What it tests |
|---|---|---|
| `simple` | 400 | one Python function given |
| `java`, `javascript` | 100, 50 | one Java or JavaScript function given |
| `multiple` | 200 | choose among 2 to 4 functions |
| `live_simple`, `live_multiple` | 258, 1,053 | user-contributed real-world APIs, one or many functions |
| `irrelevance`, `live_irrelevance` | 240, 882 | no function fits: scored as declined |

Not included: `parallel`, `parallel_multiple`, `live_parallel` and `live_parallel_multiple` need several calls per
request, which this caller does not produce; the multi-turn and agentic parts of BFCL are out of scope too.

**Our results** (fully correct call %; the two irrelevance columns: declined %):

| Approach | simple | java | javascript | multiple | live_simple | live_multiple | irrelevance | live_irrelevance | mean of 4 Python AST | time (median) | model calls |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `full-json` | 92.8 | **78.0** | **80.0** | **91.5** | 72.1 | **77.9** | 86.2 | **75.2** | **83.6** | 2.38 s | 30.8 |
| `full+spec` | **93.0** | **78.0** | **80.0** | **91.5** | 71.7 | 77.4 | 86.2 | 74.9 | 83.4 | 0.99 s | 10.5 |
| `json+spec` | 92.2 | 72.0 | 76.0 | 90.0 | 74.4 | 76.6 | **90.8** | 70.2 | 83.3 | 0.75 s | 8.6 |
| `cache+spec` | 92.2 | 72.0 | 76.0 | 90.0 | **74.8** | 76.1 | **90.8** | 70.2 | 83.3 | **0.68 s** | **8.3** |

*Mean of 4 Python AST* = `simple`, `multiple`, `live_simple`, `live_multiple`: the categories that can be put
next to the leaderboard (see below). Right function only, one-stage prompt / two-stage prompt: `simple` 99.5 / 99.0,
`java` 99.0 / 96.0, `javascript` 98.0 / 98.0, `multiple` 100 / 97.5, `live_simple` 95.0 / 90.3, `live_multiple`
96.6 / 94.9.

**What the full run shows:**

- **All four are within 0.3 points on the Python mean, and `cache+spec` is the fastest:** 3.5× faster than
  `full-json` (0.68 s vs 2.38 s), 10% faster than `json+spec`, with about a quarter of `full-json`'s model calls.
- **`full+spec` is `full-json` at 2.4× the speed.** It differs by 0.2 to 0.5 points only because bf16 rounding flips
  a few close tokens; in float32 it gives identical text (see [3.1](#31-full-json-vs-fullspec-vs-cachespec-vs-jsonspec-on-9b)).
- **The two-stage approaches lose in the function decision, not in the arguments.** They pick the right function
  less often on the live categories (90.3 vs 95.0 on `live_simple`) and call a function on more `live_irrelevance`
  requests (70.2 vs 75.2 declined). The decision prompt shows only names and descriptions, so the model cannot see
  that a function's parameters do not fit the request. They decline more often on `irrelevance` (90.8 vs 86.2),
  and once the function is right they write more fully correct calls on `live_simple`.
- **`java` and `javascript` are 4 to 6 points lower for the two-stage approaches** (6 requests in `java`,
  2 in `javascript`), mostly from the decision as well (96 vs 99 on `java`).
- **The live categories are the hard part for every approach** (72 to 78% vs 90 to 93% on `simple` and
  `multiple`): real-world APIs with many optional parameters, and gold answers that accept a narrow set of values.
- **Three requests fail by design for the two-stage approaches:** they have more than 25 functions, and the
  two-stage prompt only has letters for 25 + `none` (2 in `live_multiple`, 1 in `live_irrelevance`; counted as wrong).

**Published results for comparison.** Source: the official BFCL leaderboard
([gorilla.cs.berkeley.edu/leaderboard.html](https://gorilla.cs.berkeley.edu/leaderboard.html)), per-language data
files [data_non_live.csv](https://gorilla.cs.berkeley.edu/data_non_live.csv) (Python / Java / JavaScript Simple AST,
Multiple AST, Irrelevance) and [data_live.csv](https://gorilla.cs.berkeley.edu/data_live.csv) (Python Simple AST,
Multiple AST, Irrelevance), rank from [data_overall.csv](https://gorilla.cs.berkeley.edu/data_overall.csv). Fetched
2026-12-12; the leaderboard changes. FC = native function-calling mode, Prompt = prompt-based. These are the
leaderboard's numbers; I did not re-run any of these models.

| Model | Rank | simple | java | javascript | multiple | live_simple | live_multiple | irrelevance | live_irrelevance | mean of 4 Python AST |
|---|---|---|---|---|---|---|---|---|---|---|
| **Qwen3.5-9B, this repo, `full-json`** | – | 92.8 | *78.0* | *80.0* | 91.5 | 72.1 | 77.9 | 86.2 | 75.2 | 83.6 |
| **Qwen3.5-9B, this repo, `cache+spec`** | – | 92.2 | *72.0* | *76.0* | 90.0 | 74.8 | 76.1 | 90.8 | 70.2 | 83.3 |
| *Top of the leaderboard* | | | | | | | | | | |
| Claude-Opus-4-5 (FC) | 1 | 96.5 | 60.0 | 74.0 | 95.5 | 86.4 | 78.2 | 85.8 | 83.6 | 89.1 |
| Claude-Sonnet-4-5 (FC) | 2 | 97.8 | 62.0 | 58.0 | 95.5 | 89.5 | 78.9 | 87.9 | 85.3 | 90.4 |
| Gemini-3-Pro (Prompt) | 3 | 94.8 | 66.0 | 78.0 | 96.0 | 87.6 | 81.8 | 89.2 | 82.0 | 90.0 |
| GLM-4.6 (FC thinking) | 4 | 94.8 | 64.0 | 64.0 | 95.0 | 89.5 | 78.9 | 85.4 | 84.5 | 89.5 |
| Grok-4-1-fast-reasoning (FC) | 5 | 93.8 | 63.0 | 76.0 | 93.0 | 84.1 | 77.3 | 82.5 | 76.4 | 87.0 |
| Claude-Haiku-4-5 (FC) | 6 | 95.0 | 58.0 | 60.0 | 94.0 | 83.7 | 77.6 | 84.6 | 85.6 | 87.6 |
| *Best on the Python AST mean* | | | | | | | | | | |
| BitAgent-Bounty-8B | 36 | 94.2 | 63.0 | 60.0 | 93.0 | 90.3 | 94.0 | 96.7 | 98.3 | 92.9 |
| Qwen3-32B (Prompt) | 33 | 96.2 | 67.0 | 74.0 | 97.0 | 87.2 | 81.2 | 84.6 | 80.2 | 90.4 |
| *Similar size* | | | | | | | | | | |
| Qwen3-14B (FC) | 43 | 95.2 | 63.0 | 66.0 | 93.0 | 85.7 | 79.0 | 85.8 | 78.0 | 88.2 |
| Qwen3-8B (FC) | 39 | 95.5 | 61.0 | 62.0 | 96.5 | 84.5 | 79.7 | 81.7 | 76.5 | 89.0 |
| Qwen3-8B (Prompt) | 44 | 95.8 | 64.0 | 66.0 | 95.0 | 84.5 | 78.9 | 87.5 | 77.0 | 88.5 |
| Qwen3-4B-Instruct-2507 (FC) | 54 | 95.5 | 63.0 | 68.0 | 93.5 | 79.1 | 76.2 | 88.8 | 81.1 | 86.1 |
| Qwen3-1.7B (FC) | 71 | 91.0 | 59.0 | 62.0 | 92.5 | 76.7 | 74.3 | 80.0 | 73.1 | 83.6 |
| ToolACE-2-8B (FC) | 40 | 85.2 | 65.0 | 70.0 | 91.0 | 71.3 | 79.4 | 97.1 | 84.5 | 81.7 |
| xLAM-2-8b-fc-r (FC) | 34 | 92.5 | 65.0 | 64.0 | 93.5 | 75.6 | 66.6 | 62.1 | 64.5 | 82.0 |
| Hammer2.1-7b (FC) | 64 | 93.5 | 60.0 | 64.0 | 92.5 | 66.7 | 70.0 | 91.7 | 88.6 | 80.7 |
| Llama-3.1-8B-Instruct (Prompt) | 85 | 94.0 | 59.0 | 60.0 | 95.0 | 72.9 | 71.1 | 47.5 | 37.9 | 83.2 |

Rank is the leaderboard's overall rank, which includes multi-turn and agentic tasks not run here. Our Java and
JavaScript numbers are in italics because they are scored more leniently (see below).

**How to read the comparison:**

- **On the mean of the four Python AST categories, untrained Qwen3.5-9B with this repo's prompts (83.3 to 83.6)
  would be 51st of the leaderboard's 109 entries**; the median is 81.8. The top entries are 87 to 93, and the best is
  a fine-tuned 8B (BitAgent-Bounty-8B, 92.9).
- **The gap is almost all `live_simple`:** 72 to 75 against 84 to 90 for the top models and the Qwen3 8B to 14B
  models. On `simple` and `multiple` we are 1 to 7 points below the top (92 to 93 vs 94 to 98; 90 to 91.5 vs 93 to 97),
  and on `live_multiple` we are level with everything except BitAgent (76 to 78 vs 76 to 82).
- **Irrelevance:** on `irrelevance` we decline as often as the top models or more (86 to 91 vs 82 to 89); on
  `live_irrelevance` less often (70 to 75 vs 76 to 86). Our two-stage prompts offer `none` as an explicit option.
- **Java and JavaScript are not like for like.** BFCL makes models write Java and JavaScript values as typed
  source strings (for example `"new ArrayList<>(...)"`) and checks them strictly; our scorer accepts plain JSON
  values. Our 72 to 80 is therefore optimistic next to the leaderboard's 58 to 84.
- **The scorer is a simplified version of BFCL's AST checker** (type checks, optional parameters, string
  normalisation; no unit conversions). Numbers here are close in spirit but not official; read differences of a
  few points as noise and only the larger gaps (`live_simple`, `live_irrelevance`) as real.
- Qwen3.5 models are not in the leaderboard file. Qwen's model card for
  [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) gives a BFCL-V4 *overall* score of 66.1 (4B: 50.3), which
  includes multi-turn, agentic and web-search tasks and cannot be put next to the columns above.

Reproduce (3 to 4 h with two approaches per L4; `--resume` continues an interrupted run):

```bash
CUDA_VISIBLE_DEVICES=0 uv run python src/scripts/benchmark_bfcl.py --model qwen3.5-9b --categories all \
  --modes full-json cache+spec --dtype bfloat16 --out outputs/bfcl/qwen3.5-9b/full/gpu0.json
CUDA_VISIBLE_DEVICES=1 uv run python src/scripts/benchmark_bfcl.py --model qwen3.5-9b --categories all \
  --modes full+spec json+spec --dtype bfloat16 --out outputs/bfcl/qwen3.5-9b/full/gpu1.json
```

Result files used here: `outputs/bfcl/qwen3.5-9b/full/` (`fulljson.json`, `gpu1_fullspec_jsonspec.json`,
`cachespec.json`; the earlier `cache+spec` versions are `cachespec_before_fix.json`, `cachespec_v2.json`,
`cachespec_v3_anyorder.json`, `cachespec_v4_order.json`).

## 4. Prompt size vs number of functions

Median cost per function over the 666 distinct BFCL `multiple`/`irrelevance` functions: **79 tokens** in the one-stage prompt (signature + parameter descriptions; `full-json` is the same), **21 tokens** in the two-stage decision prompt (name + description), and **132 tokens** once for the chosen function's parameter JSON. Fixed part (instruction, chat markers, request): 93.5 one stage, 76.5 two stage. So with N functions: one stage ≈ 93.5 + 79·N; two stage ≈ 208.5 + 21·N.

| Functions N | One stage / full-json | Two stage (decision + parameters) |
|---|---|---|
| 1 | 172 | 230 |
| 2 | 252 | 250 |
| 4 | 410 | 292 |
| 10 | 884 | 418 |
| 25 | 2,068 | 734 |
| 100 | 7,994 | 2,308 |

Two stage is smaller from about 2 functions on; with 1 function the parameter JSON costs more than one signature line. Letters limit the two-stage list to 25 functions plus `none`.

## 5. Results by model size

Untrained Qwen3.5 base models on the 100 BFCL quick-check requests (50 `multiple`, 50 `irrelevance`), the four
approaches compared in [3.1](#31-full-json-vs-fullspec-vs-cachespec-vs-jsonspec-on-9b): **`full-json`**, **`full+spec`** (`full-json` with speculative decoding), **`cache+spec`**
(two-stage prompt, code writes the structure, model fills values) and **`json+spec`** (two-stage prompt, the model
writes the parameter JSON). Run on 2× NVIDIA L4 (24 GB), torch 2.6 + CUDA 12.4.

| Model | Setup | Approach | Right function | Fully correct call | Valid output | Declines (irrelevance) | Time per request (median) | Model calls |
|---|---|---|---|---|---|---|---|---|
| 0.8B | fp32, 1 GPU | `full-json` | 88% | 70% | 94% | 68% | 1.55 s | 28.6 |
| | | `full+spec` | 88% | 70% | 94% | 68% | 0.59 s | 10.6 |
| | | `cache+spec` | 86% | 68% | 100% | 6% | 0.51 s | 9.3 |
| | | `json+spec` | 86% | 68% | 100% | 6% | 0.51 s | 9.6 |
| 2B | fp32, 1 GPU | `full-json` | 90% | 78% | 98% | 88% | 1.27 s | 23.8 |
| | | `full+spec` | 90% | 78% | 98% | 88% | 0.52 s | 7.4 |
| | | `cache+spec` | 100% | 86% | 100% | 88% | 0.32 s | 5.2 |
| | | `json+spec` | 100% | 86% | 100% | 88% | 0.38 s | 5.3 |
| **4B** (default) | fp32, 1 GPU | `full-json` | 92% | 78% | 92% | 90% | 2.03 s | 23.8 |
| | | `full+spec` | 92% | 78% | 92% | 90% | 0.88 s | 7.9 |
| | | `cache+spec` | 100% | 86% | 100% | 88% | 0.62 s | 5.0 |
| | | `json+spec` | 100% | 86% | 100% | 88% | 0.69 s | 5.2 |
| 9B | fp32, 2 GPUs | `full-json` | 100% | 88% | 100% | 88% | 3.61 s | 23.9 |
| | | `full+spec` | 100% | 88% | 100% | 88% | 1.46 s | 7.0 |
| | | `cache+spec` | 100% | 86% | 100% | 90% | 0.96 s | 4.8 |
| | | `json+spec` | 100% | 86% | 100% | 90% | 1.02 s | 5.1 |
| 27B | 4-bit NF4, 2 GPUs | `full-json` | 100% | 90% | 100% | 90% | 5.58 s | 22.5 |
| | | `full+spec` | 100% | 90% | 100% | 90% | 2.17 s | 6.7 |
| | | `cache+spec` | 100% | 86% | 100% | 90% | 1.47 s | 4.8 |
| | | `json+spec` | 100% | 86% | 100% | 90% | 1.63 s | 5.0 |

*Right function / fully correct* are over the 50 `multiple` requests, *declines* over the 50 `irrelevance`
requests; one request is 2 points. The 27B model (about 55 GB in bf16) does not fit in 2×24 GB, so it runs in
4-bit (`TOOL_CALLER_QUANT=4bit`, bitsandbytes); its timings are not comparable with the others. Fallback PyTorch
kernels are used for the linear-attention layers (`flash-linear-attention` is not installed), so absolute times
are slow. Logs: `outputs/logs/`; per-request results: `outputs/bfcl/<model>/`.

- **`full+spec` gives exactly `full-json`'s accuracy at every size and is 2.3-2.6× faster** (0.8B 1.55 → 0.59 s, 9B 3.61 → 1.46 s,
  27B 5.58 → 2.17 s), with about a quarter of the model calls (7 vs 24).
- **`cache+spec` and `json+spec` give the same accuracy at every size** (86% fully correct from 2B up), and
  `cache+spec` is the fastest approach at every size (0.32 s at 2B, 0.96 s at 9B). Before the fixes in
  [3.2](#32-how-cachespec-was-fixed) `cache+spec` was 8-18 points behind. The `cache+spec` rows are from the
  current code; the other rows were not re-run after the `cache+spec` fixes.
- **Both two-stage approaches are about 3× faster than `full-json`** at every size, with about a fifth of the
  model calls, and always give valid output.
- **From 2B on the two-stage prompt picks the right function 100% of the time.** `full-json` needs 9B to get there.
- **`full-json` keeps improving with size** (70% → 90% fully correct), so at 9B and 27B it is 2-4 points more
  accurate than `json+spec`: one or two requests.
- **The untrained 0.8B never declines in the two-stage format** (6%); from 2B on it does (88-90%).
- **4B is the default:** it matches 2B and is close to 9B/27B on accuracy, and fits on one 24 GB GPU in float32,
  which the exactness tests need.

### 5.1 Hosted APIs: Gemini and OpenAI (Decisions API + two-stage vs `full-json`)

The same two-stage idea maps directly to hosted **Decisions APIs**, which score a closed set of choices in a single
pass with **zero output tokens** (no KV-cache manipulation required):

- **Stage 1 (Decision):** call the provider's Decisions API with only each function's name and description plus `none`
  (`POST /v1beta/decisions` on `gemini-decision-2`, or `POST /v1/decisions` on `gpt-6-luna`). If `none` wins, stop
  here — zero generative model tokens are spent.
- **Stage 2 (Arguments):** only when a function is chosen, send only that function's parameter JSON (`PARAMS_PROMPT`)
  to the generative model (`gemini-4-hydrogen` at `thinkingLevel="LOW"`, or `gpt-6-luna` at `reasoning_effort="low"`)
  with JSON output mode.
- **`full-json` baseline:** one-stage `FULL_JSON_PROMPT` with every function's full signature and parameter
  descriptions sent directly to `gemini-4-hydrogen` or `gpt-6-luna`.

Measured on the exact same **100 BFCL quick-check requests** (50 `multiple`, 50 `irrelevance`), 2026-12-21:

| Provider & Approach | Stage 1 → Stage 2 | Right function | Fully correct (`multiple`) | Valid | Declines (`irrelevance`) | **Overall** | Median latency (`mult` / `irr`) | Mean tokens (`dec_in` / `llm_in` / `out+thk`) | Cost / 1M reqs |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| **Gemini `full-json`** | `gemini-4-hydrogen` | 100% | **96%** | 100% | **92%** | **94%** | 2.52 s (2.48 / 2.52) | 0 / 358 / 123 | $1,460.94 |
| **Gemini `decision+hydrogen`** | `gemini-decision-2` → `gemini-4-hydrogen` | 100% | 94% | 100% | 90% | 92% | 2.08 s (2.85 / **0.33**) | 159 / 166 / 68 | **$777.34** |
| **OpenAI `full-json`** | `gpt-6-luna` | 98% | 88% | 100% | 90% | 89% | 1.54 s (1.57 / 1.47) | 0 / 245 / 48 | $48.54 |
| **OpenAI `decision+luna`** | `gpt-6-luna` (`/v1/decisions`) → `gpt-6-luna` | **100%** | **92%** | 99% | 88% | **90%** | 2.99 s (3.51 / **0.24**) | 190 / 113 / 27 | **$43.64** |
| *Cross-provider `decision+luna`* | `gemini-decision-2` → `gpt-6-luna` | *100%* | *92%* | *100%* | *90%* | *91%* | *1.43 s (1.66 / 0.30)* | *159 / 111 / 27* | *$40.25* |

- **Decisions API Stage 1 latency is ~0.24–0.35 s** with 0 output/reasoning tokens: on `irrelevance`, `decision+hydrogen`
  is **7.6× faster** than Hydrogen `full-json` (0.33 s vs 2.52 s) and OpenAI `decision+luna` is **6.1× faster** than
  Luna `full-json` (0.24 s vs 1.47 s). *(In the pure-OpenAI run, Stage 2 `gpt-6-luna` saw transient 3.20 s median API
  latency vs 1.30–1.55 s in the earlier runs; Stage 1 itself stayed at 0.25 s.)*
- **On `gpt-6-luna`, adding the Decisions API improves accuracy:** `multiple` rises from 88% to **92%** (right function
  98% → 100%) and overall rises from 89% to **90%** (91% with `gemini-decision-2`).
- **On `gemini-4-hydrogen`, `full-json` leads by 2 points (94% vs 92%):** one formatting difference on `multiple`
  (`"en"` vs `"English"` on `multiple_149`) and two `irrelevance` requests (`irrelevance_222`, `irrelevance_130`) where
  the description sounded plausible and only missing required parameters revealed the mismatch — the same trade-off
  noted in [3.3](#33-full-bfcl-v3-on-qwen35-9b-compared-with-published-models).
- **No 25-function ceiling:** `gemini-decision-2` supports up to 255 choices per request and OpenAI `/v1/decisions`
  supports up to 400 questions per request.

Reproduce (requires `GEMINI_API_KEY` and/or `OPENAI_API_KEY` in the environment or `.env`):

```bash
uv run python src/scripts/benchmark_gemini_bfcl.py --quick-check
uv run python src/scripts/benchmark_openai_bfcl.py --quick-check
```

Result files: `outputs/bfcl/gemini/quick_check.json`, `outputs/bfcl/openai-luna/quick_check.json`,
`outputs/bfcl/openai-luna/quick_check_gemini_decision.json`.

### 5.2 Cost savings of the two-call approach

Standard uncached API pricing (per 1M tokens, December 2026):

| Model | Input ($ / 1M tokens) | Output + reasoning ($ / 1M tokens) |
|---|---:|---:|
| `gemini-decision-2` (`/v1beta/decisions`) | $0.10 | $0.00 (0 output tokens) |
| `gemini-4-hydrogen` | $1.50 | $7.50 |
| `gpt-6-luna` (`/v1/decisions`) | $0.10 | $0.00 (0 output tokens) |
| `gpt-6-luna` (`/v1/chat/completions`) | $0.10 | $0.50 |

**Measured cost on the 100 quick-check requests (per 1M requests):**

| Split | Hydrogen `full-json` → `decision+hydrogen` | OpenAI Luna `full-json` → `decision+luna` |
|---|---|---|
| **Overall (50/50)** | $1,460.94 → **$777.34** (**−46.8%**, −$683.60) | $48.54 → **$43.64** (**−10.1%**, −$4.90) |
| **`multiple` (tool calls only, 2–4 tools)** | $1,786.20 → **$1,367.21** (**−23.5%**) | $59.31 → $62.77 (+5.8%) |
| **`irrelevance` (declines)** | $1,135.68 → **$187.46** (**−83.5%**) | $37.77 → **$24.52** (**−35.1%**) |

Cross-provider, `decision+luna` ($40.25–$43.64 / 1M requests, 90–91% accuracy) is **33–36× cheaper (−97%)** than
Hydrogen `full-json` ($1,460.94 / 1M requests, 94% accuracy).

**How savings scale with number of tools `N`:** using the measured BFCL per-tool token slopes from
[4. Prompt size vs number of functions](#4-prompt-size-vs-number-of-functions) (~79 tokens/tool for full signatures vs
~21 tokens/tool for name + description; Stage 2 input stays constant at ~220 tokens regardless of `N`), projected cost
per **1M requests**:

| Tools `N` | Decline rate | Hydrogen `full-json` | `decision+hydrogen` | **Hydrogen savings** | Luna `full-json` | `decision+luna` (OpenAI) | **Luna savings** |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0% | $1,584 | $1,240 | **−21.7%** | $57.76 | $61.14 | +5.9% |
| 4 | 0% | $1,821 | $1,245 | **−31.7%** | $73.56 | $65.34 | **−11.2%** |
| 10 | 0% | $2,532 | $1,257 | **−50.4%** | $120.96 | $77.94 | **−35.6%** |
| 25 | 0% | $4,310 | $1,289 | **−70.1%** | $239.46 | $109.44 | **−54.3%** |
| 100 | 0% | $13,197 | $1,446 | **−89.0%** | $831.96 | $266.94 | **−67.9%** |
| 2 | 20% | $1,499 | $995 | **−33.6%** | $56.19 | $52.45 | **−6.7%** |
| 10 | 20% | $2,447 | $1,012 | **−58.6%** | $119.39 | $69.25 | **−42.0%** |
| 25 | 20% | $4,225 | $1,043 | **−75.3%** | $237.89 | $100.75 | **−57.6%** |
| 100 | 20% | $13,112 | $1,201 | **−90.8%** | $830.39 | $258.25 | **−68.9%** |
| 10 | 50% | $2,320 | $644 | **−72.2%** | $117.03 | $56.22 | **−52.0%** |
| 25 | 50% | $4,097 | $676 | **−83.5%** | $235.53 | $87.72 | **−62.8%** |
| 100 | 50% | $12,985 | $833 | **−93.6%** | $828.03 | $245.22 | **−70.4%** |

Two-stage saves money on Hydrogen starting at **2 tools even with 0% declines** (because `gemini-decision-2` input is
15× cheaper than Hydrogen input and Stage 2 emits fewer output/thinking tokens), and on OpenAI Luna starting at **3–4
tools (0% declines)** or **2 tools (20% declines)**, scaling to **68–94% savings at 100 tools**. *(Prompt caching can
reduce `full-json` input costs when the tool catalog is completely static, though two-stage still saves on declined
requests, output/reasoning tokens, and dynamic tool sets.)*

## 6. How it works

### 6.1 The approaches

| Approach | Function decision | Parameter JSON |
|---|---|---|
| [`full-json`](docs/approaches.md#1-full-json) | the model **writes** `{"name": ..., "arguments": {...}}` | the model writes all of it, one token per call |
| [`full+spec`](docs/approaches.md#1b-fullspec) | the model **writes** the name, as in `full-json` | the model writes all of it, with **speculative decoding**: function name, structure and values guessed, checked several tokens per call |
| [`multipass`](docs/approaches.md#2-multipass) | **scored** over the function letters, two-stage prompt | **code writes the structure**, the model fills values; every step is a fresh pass from position 0 |
| [`cache`](docs/approaches.md#3-cache) | scored, two-stage | same as `multipass`, with **one cache per request**: only new tokens are processed |
| [`cache+spec`](docs/approaches.md#4-cachespec) (default) | scored, two-stage | same as `cache`, plus **speculative decoding**: values guessed from the query, checked several tokens per call |
| [`json+spec`](docs/approaches.md#5-jsonspec) | scored, two-stage | the **model writes the JSON** (code writes only `{"`), with **speculative decoding**: structure guessed from the parameter JSON, values from the query |

`multipass`, `cache` and `cache+spec` give identical answers by construction: they make the same decisions and
differ only in how much the model computes. `json+spec` and `full+spec` give exactly the text of plain greedy generation. All
are checked by the tests in float32.

Each approach name links to its explanation in [docs/approaches.md](docs/approaches.md): the prompts it uses,
how it picks the function and writes the parameters, speculative decoding and fine-tuning.

## 7. Run it

```bash
uv sync --extra dev
```

### 7.1 Choosing the base model

The base model is chosen in one place, `src/models.py`. Every command takes a short name from the
registry, a Hugging Face id, or a local folder:

| Short name | Model | Notes |
|---|---|---|
| `qwen3-0.6b` | Qwen/Qwen3-0.6B | 0.6B, standard attention; smallest and fastest on Mac |
| `qwen3.5-0.8b` | Qwen/Qwen3.5-0.8B | 0.8B, linear + full attention; slow PyTorch fallback kernels on Mac |
| `qwen3.5-2b` | Qwen/Qwen3.5-2B | 2B, same architecture as 0.8B |
| `qwen3.5-4b` (default) | Qwen/Qwen3.5-4B | 4B; float32 fits one 24 GB GPU (about 19 GB) |
| `qwen3.5-9b` | Qwen/Qwen3.5-9B | 9B; float32 needs two 24 GB GPUs (`TOOL_CALLER_DEVICE_MAP=auto`), bfloat16 fits one |
| `qwen3.5-27b` | Qwen/Qwen3.5-27B | 27B; about 55 GB in bfloat16: run in 4-bit with `TOOL_CALLER_QUANT=4bit` on 2×24 GB (`--dtype bfloat16` in the benchmark) |

```bash
export TOOL_CALLER_BASE=qwen3.5-0.8b          # switch everything (tests, scripts, CLI defaults) away from the default, qwen3.5-4b
uv run python src/scripts/benchmark_bfcl.py --model qwen3.5-0.8b --quick-check   # or per command (also an HF id)
```

Results and adapters are kept per model: `outputs/bfcl/<model>/`,
`outputs/<model>-lora-<config>/`. To add a model, add one `BaseModel(...)` entry to `BASE_MODELS`. A model needs a chat
template, the letters A–Z as single tokens, and its end-of-turn token as `eos_token`.

### 7.2 Reproduce the results

```bash
# the report's model (src/scripts/make_report.py REPORT_BASES)
export TOOL_CALLER_BASE=qwen3.5-0.8b

# 1. untrained base model: tests, BFCL quick check
uv run pytest -q                                                  # adapter tests skip until step 2
uv run python src/scripts/benchmark_bfcl.py --quick-check             # 100 BFCL requests, all 5 approaches

# 2. the three LoRA fine-tunes (PyTorch): loss and KL to the base model are logged while training
uv run toolflash build-data                                     # data/train.jsonl, data/eval.jsonl (if missing)
uv run python src/scripts/build_bfcl_data.py                    # data/train_bfcl_s.jsonl, train_bfcl_f.jsonl, eval_bfcl.jsonl
uv run toolflash train --config configs/tools.yaml              # -> outputs/$TOOL_CALLER_BASE-lora-tools
uv run toolflash train --config configs/bfcl_s.yaml             # -> outputs/$TOOL_CALLER_BASE-lora-bfcl_s
uv run toolflash train --config configs/bfcl_f.yaml             # -> outputs/$TOOL_CALLER_BASE-lora-bfcl_f

# 3. fine-tuned models: adapter tests, two-stage variants on BFCL
uv run pytest -q -m model
for c in tools bfcl_s bfcl_f; do
  uv run python src/scripts/benchmark_bfcl.py --quick-check --model outputs/$TOOL_CALLER_BASE-lora-$c --modes cache+spec json+spec
done

# 4. fixed function set: learned functions vs listed functions, on all 300 held-out requests (data/eval.jsonl)
uv run toolflash train --config configs/tools.yaml --prompt learned   # -> outputs/$TOOL_CALLER_BASE-lora-tools-learned
uv run python src/scripts/eval_local.py --model $TOOL_CALLER_BASE --modes full-json --limit 0
for c in tools bfcl_s bfcl_f; do
  uv run python src/scripts/eval_local.py --model outputs/$TOOL_CALLER_BASE-lora-$c --modes cache+spec --limit 0
done
uv run python src/scripts/eval_local.py --model outputs/$TOOL_CALLER_BASE-lora-tools-learned --modes learned --limit 0

# 5. the report: outputs/report.md (the README tables are maintained by hand, not by this script)
uv run python src/scripts/make_report.py
```

- **`src/scripts/benchmark_bfcl.py`** downloads BFCL v3 (`multiple`, `irrelevance`) from Hugging Face to
  `data/bfcl/`. `--quick-check` runs a fixed sample of 50 + 50 requests; without it, all `multiple` and `irrelevance`
  requests (440). `--categories` picks others; `--categories all` runs every single-call category (`simple java
  javascript multiple live_simple live_multiple irrelevance live_irrelevance`: 3,183 requests, see
  [3.3](#33-full-bfcl-v3-on-qwen35-9b-compared-with-published-models)). Other options: `--modes`,
  `--limit N`, `--dtype`, `--resume`.
- **Each benchmark call starts with an empty prompt cache:** every BFCL request has its own functions, so no mode
  may reuse another's prompt.

## 8. Use it

```bash
# one request with the built-in tools (default: the default base model's adapter)
uv run toolflash call "Split \$84.60 between 3 people" --execute
# your own functions (OpenAI / BFCL format)
uv run toolflash call "Area of a triangle with sides 3, 4 and 5?" \
    --model outputs/qwen3.5-4b-lora-bfcl_s --functions examples/functions.json --mode cache+spec --tokens
```

```python
from toolflash import ToolCaller

tc = ToolCaller.load("outputs/qwen3.5-4b-lora-bfcl_s")        # or "qwen3.5-4b" for the untrained base
functions = [{"name": "weather.get", "description": "Weather for a city.",
              "parameters": {"type": "object", "required": ["city"],
                             "properties": {"city": {"type": "string"},
                                            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}}}]
c = tc.call("Weather in Lisbon in fahrenheit", functions + ["none"], mode="cache+spec")
c.tool, c.tool_probabilities, c.arguments, c.stats
```

## 9. Tests

```bash
uv run pytest -q -m "not model"   # fast: schemas, prompts, value parsing, guessing, rollback, BFCL scoring
uv run pytest -q                  # + real-model checks in float32 on the selected base model and its adapter
```

The real-model checks: `multipass`, `cache` and `cache+spec` return the same function and arguments on BFCL-style
functions (numbers, arrays, booleans, enums); `json+spec` and `full+spec` produce exactly the text of plain greedy generation;
rollback leaves the cache as if the rejected guess was never fed.

Last runs, on NVIDIA L4 GPUs (torch 2.6 + CUDA 12.4,
untrained bases, no adapters, so the 5 adapter tests skip): 52 passed, 5 skipped on Qwen3.5-0.8B, 2B, 4B and 9B
(9B in float32 over two GPUs: `TOOL_CALLER_DEVICE_MAP=auto`). The KV cache is passed to the model as
`past_key_values=`: the old `cache=` keyword is silently ignored by transformers 5.20.2 and made cached decoding
produce garbage.

## 10. Layout

```
src/                        the `toolflash` package (installed under that name; pyproject.toml maps src/ to it)
  models.py                 base-model registry and selection
  model.py                  ToolCaller: prompts, the modes, schema-guided walk, speculative decoding
  schema.py                 tool specs: built-in and JSON-schema functions, decision line, parameter JSON, validation
  tools/
    __init__.py             built-in tools (calculator, get_weather): implementations, validation
    tools.json              built-in tool definitions
  data.py, train.py         synthetic data and LoRA training
  evaluate.py, cli.py       evaluation, `toolflash` CLI
  scripts/
    benchmark_bfcl.py         BFCL benchmark (download, run, score, summary)
    benchmark_gemini_bfcl.py  BFCL benchmark for Gemini Decisions API + Gemini 4 Hydrogen
    benchmark_openai_bfcl.py  BFCL benchmark for OpenAI Decisions API + OpenAI Luna (gpt-6-luna)
    build_bfcl_data.py        BFCL training data (small, full) and validation set, from BFCL live
    eval_local.py             fixed-set eval on data/eval.jsonl (built-in tools), several modes
    make_report.py            results report: outputs/report.md (README tables are written by hand)
configs/                    tools.yaml (your tools; --prompt learned for the learned mode), bfcl_s.yaml (BFCL
                            small set), bfcl_f.yaml (BFCL full set)
examples/functions.json     example function schemas for `toolflash call --functions`
tests/                      test_toolcall.py, test_speculative.py, test_model.py
docs/approaches.md          how the approaches work: prompts, decoding, fine-tuning
```

## 11. Notes

- The BFCL scorer is a simplified version of BFCL's AST checker (see `src/scripts/benchmark_bfcl.py`), so the numbers
  compare the approaches here; the leaderboard comparison in 3.3 is indicative, and Java/JavaScript are scored more
  leniently than on the leaderboard.
- BFCL's `live_multiple_1052-79-0` has its gold answer under the id `live_multiple_1052-279-0` upstream; the
  benchmark matches gold answers by id prefix and stops at startup if any request has none.
- Qwen3.5-0.8B uses Gated DeltaNet linear attention in 18 of its 24 layers. On CUDA, install
  `flash-linear-attention` and `causal-conv1d` for fast kernels; on Mac transformers uses a slower PyTorch
  fallback, which is why its timings are about 2× those of Qwen3-0.6B.
- Older runs in `outputs/` (`toolcall-smoke`, `bfcl/results.json`, logs) are from Qwen3.5-0.8B with the earlier
  one-stage prompt.
