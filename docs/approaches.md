# How the approaches work

Detailed explanation of each approach in the [README table](../README.md#how-it-works). Every example uses the
same BFCL request, `multiple_107`:

> *"What is the density of a substance with a mass of 45 kg and a volume of 15 m³?"*
> functions: `mix_paint_color`, `calculate_density`, `none`

**Contents**

1. [`full-json`](#1-full-json): one stage, the model writes everything
   (and [`full+spec`](#1b-fullspec): the same, with speculative decoding)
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

## 1b. `full+spec`

`full-json` with [speculative decoding](#speculative-decoding): the same one-stage prompt and the same answer
(`{"name": ..., "arguments": {...}}`, written by the model, greedily), but the code guesses ahead and checks
several tokens per call. The text is exactly that of plain greedy generation, so accuracy is `full-json`'s.

What is guessed (`_full_draft` in `src/model.py`):

- **the opening** `{"name": "`, then **the function name**: the rest of the name that every function starting with
  what was written shares (the names are in the prompt), and once it is unique, the joint
  `", "arguments": {"` and the first key;
- **the arguments**, as in `json+spec`: the next key in schema order, the closing brace, and values from the query.

```
feed prompt + guess [{"name": "]                       → accepted
feed [...]         + guess [calculate_density", "arguments": {"mass": ]   → accepted up to the value
feed [4]           + guess [5· kg]                      → 45, ...
```

There is no function letter and no second stage, so the whole prompt (every function's parameters) is read, as in
`full-json`; only the number of model calls drops (24 → about 7 on Qwen3.5-9B).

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
| Optional key | model decides at the token where "next key" and "close" branch (`], "unit":` vs `]}`); a key it passed over stays available | only known keys, each once |
| String | model generates until a token containing an unescaped `"` (`",`, `"}`, or merged: `.",`) | no quotes inside |
| Number, array, object | model generates until `,` or `}` outside brackets | parsed with `json.loads` |
| Enum, boolean | model scores the allowed values (`true` vs `false`; `"Comedy"` vs `"Comedy-drama"`: "end" = every closing-quote token) | always an allowed value |

**Which key comes next.** The candidates are the parameters not written yet, in schema order, up to and including
the first required one, plus "close" once no required parameter is left. A required parameter with nothing optional
before it is written without a decision (no model call). An optional parameter the model passed over stays a
candidate, so the model can write keys in its own order: for *"red shoes in size 8"* it writes `category` first and
then `color`, where a strict schema order put `"red"` into `brand`.

**Where the code stops.** Four rules keep the code-written text in the tokens the model itself would write
(`boundary_text`, `string_end`, `_open_string` and the `pending` text in `_call_schema`, `src/model.py`):

1. **The code stops at `":`; the model writes the space and what follows.** The tokenizer attaches the space to
   the first token of every value: ` [`, ` true`, ` null`, ` -` of a negative number, ` "` of a string, and for a
   string that starts with punctuation ` "#`, ` "/`, ` "(`, ` "$`, ` ""` (empty). Writing `": ` or `": "` forced the
   wrong token: `{"pointA": 3}` instead of `[3, 4]` (README, section 3.2), `"b": 11` instead of `-11`, `"123"`
   instead of `"#123"`. For a string parameter the first token is the most likely one that starts with ` "`, so
   the value is still always a string. With speculation (`cache+spec`) the plain ` "` (strings) or ` ` (numbers)
   is guessed and checked in the call that is made anyway, so this costs no extra call in the usual case.
2. **The token that ends a value is not fed.** Its value part (`]` of `],`, `.` of `.",`) is written together
   with the next boundary and the whole boundary is tokenized at once, so the model chooses between `],` and
   `]}`. Before, the code fed a lone `]` (a token the model never writes there) and asked `,` vs `}` after it:
   the model almost always closed the object, so optional parameters after an array were dropped
   (`significance_level`: 0.002 to include, 0.89 now).
3. **A string ends at the first unescaped quote anywhere in a token**, not only at a token starting with `"`.
   Otherwise `."` was taken as text: `"Liverpool F.C.\", \"include_stats"`.
4. **String enums never feed the closing quote either.** Where one option ends and a longer one goes on
   (`Comedy` / `Comedy-drama`), "end" is scored as the total probability of all tokens that start with a quote
   (`",` `"}` ...). Feeding a lone `"` made the model close the object afterwards (`cast` dropped after `genre`:
   0.0005 to include, 0.9999 now) and made `-drama` look likelier than the end of the string.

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

**Training.** `toolflash train --config configs/tools.yaml --prompt learned`, otherwise as in
[fine-tuning](#fine-tuning): the tools examples, with everything after the prompt as the target (name, JSON,
end of turn). Sequences are about 100 tokens instead of about 190, so training is about 2× faster.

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

Produces the LoRA adapters for the fine-tuned two-stage runs (and, with `--prompt learned`, for
[`learned`](#6-learned)). Training uses the two-stage format:

```
[stage 1 prompt: calculator, get_weather, none]  →  A                                   ← target
[stage 2 turn: parameters of calculator]          ←  written by code, context only
                                                  →  {"expression": "2340 * 17.5 / 100"}  ← target
```

**Three configs**, one per kind of training data (`toolflash train --config …`; adapter in
`outputs/<base>-lora-<config>`):

| Config | Data | Examples | Steps | Held-out set | Time |
|---|---|---|---|---|---|
| `configs/tools.yaml` | your tools: a fixed set you define (now the built-in calculator and get_weather, `src/tools/tools.json`), synthetic requests from `toolflash build-data` | 1,400 of `data/train.jsonl` | 175 | `data/eval.jsonl` (60) | 13 min |
| `configs/bfcl_s.yaml` | BFCL small: 600 requests with a fitting function + 400 where none fits | 1,000 | 125 | `data/eval_bfcl.jsonl` (100) | 21 min |
| `configs/bfcl_f.yaml` | BFCL full: every remaining usable request, 1,072 + 827 | 1,899 | 237 | `data/eval_bfcl.jsonl` (100) | 37 min |

All three: 1 epoch, batch 8, learning rate 3e-4 with warmup and cosine decay, LoRA rank 16. Times: Qwen3.5-0.8B
on an M4 Pro, PyTorch, including the held-out checks. A few sequences over 1,024 tokens are skipped.

- **Loss:** cross-entropy on the letter, the argument tokens and the end of turn.
- **Checked while training** (printed and saved in the adapter's `history.json`):
  - every `log_every` steps: the training loss, the tool accuracy, and the **KL divergence to the base model** on
    the latest batch;
  - every `eval_every` steps and at the end: the **held-out loss** and **KL to the base model** on the held-out
    set; at the start and end also full tool calls on it, as at inference.

  KL is KL(fine-tuned ‖ base) per answer token, the base being the same model with the LoRA adapter switched off
  (`disable_adapter()`), both without dropout. It is 0 at the start, because LoRA starts as a no-op, and shows
  how far training has moved the answer distribution away from the untrained model. A held-out loss that stops
  falling while KL keeps growing means the model is moving away from the base without getting better.
- **Tool order** is reshuffled every epoch, so the letter has to be read, not memorized.
- **Adapters (LoRA rank 16):** every linear layer except the LM head. For a model in the registry the list can
  be given explicitly; for other models it is found automatically.
- **BFCL data** (`src/scripts/build_bfcl_data.py`): BFCL `live_simple`/`live_multiple` requests with their own
  functions, gold function and arguments (first accepted value per argument, checked against the schema), and
  BFCL `live_irrelevance` requests labelled `none`. The functions are shuffled and `none` is listed last, as at
  inference. Requests that share a function name or a query with the benchmark (`multiple`, `irrelevance`) are
  dropped: 1,132 usable requests with a fitting function and 867 without remain. 60 + 40 of them are held out
  first as the validation set (`data/eval_bfcl.jsonl`); the small and full sets come from the rest. BFCL
  `simple` isn't used: 255 of its 400 requests share a function with `multiple`, and 97 share the exact query.
- **MLX was tested and not adopted:** on the real training batches it was no faster for Qwen3-0.6B (about
  2.5–3.2 s per step vs 2–3 s in PyTorch) and about 75× slower for Qwen3.5-0.8B (about 300 s per step).
