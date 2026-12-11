# How the approaches work

Detailed explanation of each approach in the [README table](../README.md#how-it-works). Every example uses the
same BFCL request, `multiple_107`:

> *"What is the density of a substance with a mass of 45 kg and a volume of 15 m³?"*
> functions: `mix_paint_color`, `calculate_density`, `none`

**Contents**

1. [`full-json`](#1-full-json): one stage, the model writes everything
2. [`multipass`](#2-multipass): two stages, code writes the structure, no cache
3. [`cache`](#3-cache): as `multipass`, with one cache
4. [`cache+spec`](#4-cachespec) (default): as `cache`, with speculative decoding
5. [`json+spec`](#5-jsonspec): two stages, the model writes the JSON, with speculative decoding
6. [`learned`](#6-learned): two stages in one prompt, no function list
7. Shared techniques: [speculative decoding](#speculative-decoding), [fine-tuning](#fine-tuning)

---

## 1. `full-json`

One stage: the model picks the function and writes its arguments in the same answer.

### The only stage: pick and write

**Prompt.** One prompt with every function's full signature, listed by name (277 tokens for the example):

```
<|im_start|>system
You are a tool-calling model. Pick the tool for the user's request and reply with one JSON object: {"name": <tool name>, "arguments": {<argument name>: <value>, ...}}. If no tool fits, use the name "none". Write nothing else.<|im_end|>
<|im_start|>user
Tools:
- mix_paint_color(color1: string, color2: string, lightness?: integer): Combine two primary paint colors and adjust the resulting color's lightness level.
   - color1: The first primary color to be mixed.
   - color2: The second primary color to be mixed.
   - lightness: The desired lightness level of the resulting color in percentage. The default level is set to 50%.
- calculate_density(mass: integer, volume: integer, unit?: string): Calculate the density of a substance based on its mass and volume.
   - mass: The mass of the substance in kilograms.
   - volume: The volume of the substance in cubic meters.
   - unit: The unit of density. Default is kg/m³
- none: no tool is needed, or no tool fits the request

Request: What is the density of a substance with a mass of 45 kg and a volume of 15 m³?<|im_end|>
<|im_start|>assistant
<think>

</think>

{"name": "calculate_density", "arguments": {"mass": 45, "volume": 15}}
```

**Function decision.** The model writes the function's name inside the JSON.

**Parameters.** The model writes every token, one forward call each (24 calls here), with HF `generate`, and
stops when the JSON object is complete. An answer without a JSON object counts as declining.

> The *one-stage* prompt in the README's prompt-size table is this listing with letters instead of dashes: the
> format `multipass`, `cache`, `cache+spec` and `json+spec` used before the two-stage change.

---

## 2. `multipass`

Two stages: stage 1 picks the function from a short list, stage 2 shows only that function's parameters. The
code writes the JSON structure and the model fills in the values. **Every step is a fresh forward pass from
position 0**, with no cache.

### Stage 1: pick the function

**Prompt.** Only each function's name and description, one letter per function (126 tokens):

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

**Decision.** One forward pass over the 126 tokens. Only the letter tokens in use are compared (`A`, `B`, `C`),
and their softmax is the probability of each function: fine-tuned `calculate_density 0.9999`, untrained
`none 0.988`. `none` is always the last letter; if it wins, the answer ends here and stage 2 is skipped.

### Stage 2: write the parameters

**Prompt.** The chosen function's definition is looked up (`src/tools/tools.json` for the built-in tools,
each request's own function schemas for BFCL or `--functions`). A new turn with only its parameter JSON is
appended right after the letter (124 tokens):

```
B<|im_end|>
<|im_start|>user
Parameters of calculate_density:
{"mass": {"type": "integer", "required": true, "description": "The mass of the substance in kilograms."}, "volume": {"type": "integer", "required": true, "description": "The volume of the substance in cubic meters."}, "unit": {"type": "string", "required": false, "description": "The unit of density. Default is kg/m³"}}

Write its arguments for the request as one JSON object: {<parameter>: <value>, ...}.<|im_end|>
<|im_start|>assistant
<think>

</think>

{"mass": 45, "volume": 15}<|im_end|>
```

- **Same conversation.** Stage 2 continues stage 1 as a new turn, so the two stages read as one chat.
- **Built from the tokenizer's chat template** (`params_turn()` in `src/model.py`), so the format
  works for any chat model.
- **Flat parameter JSON**, keyed by parameter name. A standard JSON schema
  (`{"type": "object", "properties": ...}`) was tried first. The untrained model then copied that wrapper into
  its answer: 60% valid output for `json+spec` with Qwen3.5-0.8B, vs 100% with the flat layout.

**Writing the answer.** The function's parameters are known, so the code writes the JSON structure, and the
model is only asked what depends on the request:

```
{"mass": 45, "volume": 15}
└─code─┘ └model┘└──code──┘ └model┘ └ model decided: close here instead of adding the optional `unit`
```

| Parameter kind | Who / how | Guarantee |
|---|---|---|
| Required key | code writes it | always present |
| Optional key | model decides at the token where "next key" and "close" branch (`, "unit": ` vs `}`) | only known keys, schema order |
| String | model generates until a token starting with `"` | no quotes inside |
| Number, array, object | model generates until `,` or `}` outside brackets | parsed with `json.loads` |
| Enum, boolean | model scores the allowed values (`true` vs `false`) | always an allowed value |

Each value token and each optional-key decision is a fresh forward pass over the whole sequence, both prompts
included. For the example: **8 calls, 911 positions processed**.

---

## 3. `cache`

Same prompts, same decisions and same answer as [`multipass`](#2-multipass). The difference: **one cache per
request**, so the model processes each token only once.

### Stage 1: pick the function

The [stage-1 prompt](#2-multipass) (126 tokens) is fed once and the letter is scored as in `multipass`. The
cache is kept for stage 2.

### Stage 2: write the parameters

The letter and the [stage-2 turn](#2-multipass) are fed in one call on top of the stage-1 cache, so the query
isn't processed again; only the parameter JSON is new input. The code writes the structure and the model fills
the values, as in `multipass`. Code-written text (`, "volume": `) is queued and fed in **one** call together with
the next token that needs a prediction. For the example: **7 calls, 264 positions processed**.

---

## 4. `cache+spec`

The default. Same as [`cache`](#3-cache), plus [speculative decoding](#speculative-decoding): values are guessed
from the query and several tokens are checked per call. The answer is identical to `cache` and `multipass`.

### Stage 1: pick the function

Same as `cache`: the [stage-1 prompt](#2-multipass) is fed once, the letter is scored, the cache is kept.

### Stage 2: write the parameters

The [stage-2 turn](#2-multipass) is fed on the cache and the code writes the structure, as in `cache`. While the
model writes a value, the code guesses its continuation from the query (`4` → `5 kg`) and checks the guess in
the same call.

Real trace of fine-tuned `cache+spec` on the example (`·` separates tokens):

```
feed 126 tokens (stage 1)                          → B (scored, p = 0.9999)
feed 129 tokens: B + stage 2 + {"mass":             → 4
feed [4]  + guess [5· kg]       1 of 2 accepted     → ,      "45" from the query; " kg" rejected (value ended)
feed [, "volume": ]                                → 1
feed [1]  + guess [5· m·³]      1 of 3 accepted     → }      the model closes: optional `unit` left out
                                        {"mass": 45, "volume": 15}   5 calls (cache: 7, multipass: 8)
```

---

## 5. `json+spec`

Same stage 1 as [`cache`](#3-cache), but in stage 2 **the model writes the JSON itself**, with
[speculative decoding](#speculative-decoding) of both structure and values. The output is exactly the text of
plain greedy generation.

### Stage 1: pick the function

Same as `cache`: the [stage-1 prompt](#2-multipass) is fed once, the letter is scored, the cache is kept.

### Stage 2: write the parameters

The [stage-2 turn](#2-multipass) is fed on the cache. The code then writes only `{"`. The model writes the rest
(keys, values, separators, closing brace) greedily, so it can choose its own layout. Most of it is predictable,
so the code guesses ahead:

- **structure from the parameter JSON:** the next key in schema order (`, "volume": `), following the layout the
  model already chose (`,\n  "volume": `), and the closing brace
- **values from the query:** `45`, `15`, `Las Vegas`

```
feed 126 tokens (stage 1)                                 → B (scored)
feed [B + stage 2 + {"]  + guess [mass·":· ]      3 of 3     → 4       key from the parameter JSON
feed [4]                 + guess [5· kg]          1 of 2     → ,
feed [4 5 ,]             + guess [ "·volume·":· ]  4 of 4    → 1       next key, schema order
feed [1]                 + guess [5· m·³]         1 of 3     → }  (complete)
              13 tokens written by the model in 5 calls; 9 of 12 guessed tokens accepted (full-json: 24 calls)
```

---

## 6. `learned`

Two stages in **one prompt**, fine-tuned on a fixed set of functions: the model knows them without reading them,
so neither the function list nor the parameter JSON is in the prompt. (This example uses the built-in
`get_weather`, since `learned` only knows the functions it was trained on.)

**Prompt.** Only an instruction and the request. Both stages are answered in the same assistant turn: the
function's name on the first line, its arguments on the next.

```
<|im_start|>system
You are a tool-calling model for a fixed set of tools. Write the name of the tool for the user's request, or none, then its arguments as one JSON object on the next line. Write nothing else.<|im_end|>
<|im_start|>user
Request: temperature in Oslo tomorrow in fahrenheit<|im_end|>
<|im_start|>assistant
<think>

</think>

get_weather
{"location": "Oslo", "date": "tomorrow", "unit": "fahrenheit"}<|im_end|>
```

### Stage 1: pick the function (logits)

The function is chosen from the model's logits, not generated freely. Each known function is a token sequence:
its name plus a newline (`calculator\n`, `get_weather\n`), or `none` plus end of turn. These sequences are
scored by the same branch walk used for optional parameters in [`multipass`](#2-multipass), so the answer is
always a known function. Their first tokens differ, so it takes **one forward pass**. If `none` wins, the answer
ends here and stage 2 is skipped.

### Stage 2: write the parameters (with speculative decoding)

No parameter JSON is added: the code already knows the chosen function's parameters, so it continues on the
same cache right after the name. As in [`cache+spec`](#4-cachespec), the code writes the JSON structure, the
model fills the values, and each value is guessed from the request and checked several tokens per call with
[speculative decoding](#speculative-decoding).

**Training.** `configs/learned.yaml` (`prompt: learned`), otherwise as in [fine-tuning](#fine-tuning): the same
500 built-in examples, with everything after the prompt as the target (name, JSON, end of turn). Sequences are
about 100 tokens instead of about 190, so training is about 2× faster.

**Limits.** It works only on the functions it was trained on, and adding or changing one means retraining. It
can't be measured on BFCL, so it is tested on held-out requests for the same functions.

---

## Shared techniques

### Speculative decoding

Used by `cache+spec`, `json+spec` and `learned`: guess several tokens and check them in one call. The answers
are the same as without guessing.

**Guessing ("prompt lookup").** The value so far (e.g. `Las`) is looked up in the query, in the query with
digit-group commas removed (`2,340` → `2340`), and in the function's parameter JSON (enum values,
descriptions). The text after the longest match, up to 2 words and never past punctuation, is the guess
(`Las` → ` Vegas to`).

**Checking.** The just-chosen token and the guess are fed in **one** call, keeping the logits at every position.
Guessed tokens are accepted left to right while each equals the model's own greedy choice. The output is
therefore identical to decoding without guesses, and the prediction after the last accepted token comes for free.

**Rejection and rollback.** The cache is copied before checking (about 1 ms). This works for any cache type,
including Qwen3.5's linear-attention state, which can't be truncated. On a partial rejection the copy is
restored and the accepted tokens are queued, to be fed with the next token. The prediction after them is already
known from the check, so **a rejection costs no extra call**.

**Settings.** Guesses of at least 2 tokens, at most 2 words, triggered by a match of at least 1 character
(`ToolCaller.min_draft_tokens`, `max_draft_words`, `min_draft_match`), chosen by sweeps on BFCL and the local
data. On Apple MPS a call that checks several tokens costs more than a one-token call, so a guess must be
accepted often enough to pay for itself. Guessing the rest of the sentence was tried first: only 11% of guessed
tokens were accepted on BFCL.

**float32.** A guessed token is scored inside a multi-token chunk instead of one at a time. The two round
differently in bfloat16, which can flip an uncertain greedy choice of an untrained model. In float32 the
guessing modes match plain decoding exactly, so the benchmark and the eval run in float32.

### Fine-tuning

Produces the LoRA adapters for the fine-tuned two-stage runs (and, with its own prompt, for
[`learned`](#6-learned)). Training uses the two-stage format, on synthetic requests for the two built-in tools
(`src/data.py`), and for the mixed adapter also on real BFCL requests with their own functions
(`src/scripts/build_mix_data.py`):

```
[stage 1 prompt: calculator, get_weather, none]  →  A                                   ← target
[stage 2 turn: parameters of calculator]          ←  written by code, context only
                                                  →  {"expression": "2340 * 17.5 / 100"}  ← target
```

- **Loss:** the letter, the argument tokens and the end of turn.
- **Tool order** is reshuffled every epoch, so the letter has to be read, not memorized.
- **Adapters (LoRA rank 16):** every linear layer except the LM head. For a model in the registry the list can
  be given explicitly; for other models it is found automatically.
- **Mixed data** (`src/scripts/build_mix_data.py` → `data/train_mix.jsonl`): 400 built-in examples, 600 BFCL
  `live_simple`/`live_multiple` requests with their functions, gold function and arguments (first accepted value
  per argument, checked against the schema), and 400 BFCL `live_irrelevance` requests labelled `none`. In these
  examples the functions are shuffled and `none` is listed last, as at inference. Requests that share a function
  name or a query with the benchmark (`multiple`, `irrelevance`) are dropped. BFCL `simple` isn't used: 255 of
  its 400 requests share a function with `multiple`, and 97 share the exact query.
- **MLX was tested and not adopted:** on the real training batches it was no faster for Qwen3-0.6B (about
  2.5–3.2 s per step vs 2–3 s in PyTorch) and about 75× slower for Qwen3.5-0.8B (about 300 s per step).

**Configs** (Qwen3.5-0.8B on an M4 Pro, PyTorch):

| Config | Data | Steps | Time |
|---|---|---|---|
| `configs/smoke.yaml` | 500 built-in | 63 | 4.5 min |
| `configs/long.yaml` | 1,400 built-in | 175 | 11 min |
| `configs/mix.yaml` | 1,400 mixed | 175 | 15 min |
| `configs/train.yaml` | 4,000 built-in, 2 epochs | 1,000 | not run |
