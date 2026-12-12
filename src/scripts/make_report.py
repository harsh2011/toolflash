"""Build the results report from saved runs: outputs/report.md, and the generated block of README.md.

Reads outputs/bfcl/<model>/quick_check.json (src/scripts/benchmark_bfcl.py --quick-check) for the report's base models
(REPORT_BASES) and their LoRA adapters, into one benchmark table, and measures one-stage vs two-stage prompt sizes on the
same requests with each model's tokenizer.

Run:  uv run python src/scripts/make_report.py [--bases qwen3.5-0.8b ...]
"""

from __future__ import annotations

import argparse
import datetime
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from benchmark_bfcl import QUICK_CHECK_PER_CATEGORY, load_examples, sample  # noqa: E402

from toolflash import models, schema  # noqa: E402
from toolflash.common import LETTERS  # noqa: E402
from toolflash.model import build_prompt, encode, params_turn  # noqa: E402

START, END = "<!-- report:start -->", "<!-- report:end -->"
# The prompt used before the two-stage change: every function's full signature, letters, answer on the next line.
ONE_STAGE_SYSTEM = ("You are a tool-calling model. Pick the tool for the user's request by writing its letter. "
                    "If that tool takes arguments, write them on the next line as one JSON object. Write nothing else.")


def one_stage_prompt(tok, query: str, tools: list) -> str:
    listing = "\n".join(f"{LETTERS[i]}. {schema.render(t)}" for i, t in enumerate(schema.normalize_all(tools)))
    chat = [{"role": "system", "content": ONE_STAGE_SYSTEM},
            {"role": "user", "content": f"Tools:\n{listing}\n\nRequest: {query}"}]
    return tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def prompt_sizes(tok, requests: list[tuple[str, list, str]]) -> dict:
    """requests: (query, tools, gold tool name). Median token counts."""
    n = lambda text: len(encode(tok, text))  # noqa: E731
    one, dec, par, tot = [], [], [], []
    for q, tools, gold in requests:
        one.append(n(one_stage_prompt(tok, q, tools)))
        d = n(build_prompt(tok, q, tools))
        p = 0 if gold == "none" else n(params_turn(tok, next(t for t in tools if schema.normalize(t)["name"] == gold)))
        dec.append(d)
        tot.append(d + p)
        if p:
            par.append(p)
    med = lambda xs: statistics.median(xs) if xs else 0  # noqa: E731
    return {"one": med(one), "dec": med(dec), "par": med(par), "tot": med(tot),
            "one_range": (min(one), max(one)), "dec_range": (min(dec), max(dec))}


EXAMPLE_ID = "multiple_107"  # the density question, used to show the prompts


def prompt_example(tok) -> list[str]:
    """The three prompts for one BFCL request, exact text, with token counts and what each contains."""
    e = next(x for x in load_examples() if x["id"] == EXAMPLE_ID)
    tools = e["functions"] + ["none"]
    gold = next(iter(e["gold"]))
    fn = next(f for f in e["functions"] if f["name"] == gold)
    one, dec, par = one_stage_prompt(tok, e["query"], tools), build_prompt(tok, e["query"], tools), params_turn(tok, fn)
    n = lambda t: len(encode(tok, t))  # noqa: E731
    letter = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[[f["name"] for f in e["functions"]].index(gold)]
    block = lambda t: ["```", t.rstrip("\n"), "```"]  # noqa: E731
    return [
        "#### What the prompts look like", "",
        f"Request `{EXAMPLE_ID}`: *\"{e['query']}\"*, with {len(e['functions'])} functions plus `none`. "
        f"Exact text as the model receives it (`{tok.name_or_path}` chat template):", "",
        f"**One stage: {n(one)} tokens** (the earlier format). Every function with its full signature, then one line "
        "per parameter description; the model answers with a letter and, on the next line, the arguments. Every "
        "function's parameters are read, although only one function is used.", "",
        *block(one), "",
        f"**Two stage, step 1, decision: {n(dec)} tokens.** Only each function's name and description. The next "
        "token is the letter; one forward pass gives every function's probability. `none` is always last; if it "
        "wins, the answer ends here.", "",
        *block(dec), "",
        f"**Two stage, step 2, parameters: {n(par)} tokens**, added only after a function is chosen (here `{letter}`, "
        f"`{gold}`). A new turn appended to the same conversation, so the cache of step 1 is kept and the question "
        "isn't processed again. It holds only the chosen function's parameter JSON, keyed by parameter name (type, "
        "required, description, and enum and default when present), taken from the function's stored definition. "
        "The model then writes the arguments.", "",
        *block(letter + par), "",
        f"Total for this request: one stage {n(one)} tokens; two stage {n(dec)} + {n(par)} = {n(dec) + n(par)} "
        f"tokens, of which the decision step reads {n(dec)} ({100 * (1 - n(dec) / n(one)):.0f}% less than one "
        "stage). The saving grows with the number of functions, since step 1 lists them briefly and step 2 shows only "
        "one. For a request with a single short function, the two stages together can be longer than one stage, "
        "because the parameter JSON is wordier than a one-line signature.", "",
    ]


def prompt_read(tok, base: str) -> list[str]:
    """Prompt tokens each model actually reads per request in the benchmark runs: the decision prompt always, the
    parameter turn only when it chose a function (full-json: its single prompt)."""
    exs = {e["id"]: e for e in load_examples()}
    n = lambda t: len(encode(tok, t))  # noqa: E731
    cache: dict = {}
    rows = []
    for label, suffix, mode in APPROACHES:
        if mode not in ("full-json", "cache+spec"):  # the other two-stage modes read the same prompts as cache+spec
            continue
        runs = read(f"outputs/bfcl/{base}{suffix}/quick_check.json") or []
        runs = [r for r in runs if r["mode"] == mode]
        if not runs:
            continue
        dec, par, chosen = [], [], 0
        for r in runs:
            e = exs[r["id"]]
            tools = e["functions"] + ["none"]
            if mode == "full-json":
                dec.append(cache.setdefault(("fj", r["id"]), n(build_prompt(tok, e["query"], tools, full_json=True))))
                par.append(0)
                continue
            dec.append(cache.setdefault(("dec", r["id"]), n(build_prompt(tok, e["query"], tools))))
            fn = next((f for f in e["functions"] if f["name"] == r["tool"]), None)
            par.append(cache.setdefault(("par", r["id"], r["tool"]), n(params_turn(tok, fn))) if fn else 0)
            chosen += fn is not None
        name = {"": "untrained", **{sfx: label for label, sfx, _, _ in FINETUNES}}[suffix]
        mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
        if mode == "full-json":
            rows.append([name, "`full-json` (one prompt, all signatures)", f"{mean(dec):.0f}", "–", "–", f"{mean(dec):.0f}"])
        else:
            rows.append([name, "two stage (`multipass` … `json+spec`)", f"{mean(dec):.0f}",
                         f"{chosen} of {len(runs)}", f"{mean(par):.0f}", f"{mean(dec) + mean(par):.0f}"])
    return [f"#### Prompt tokens actually read per request ({base}, untrained and finetuned)", "",
            "The prompt text is the same for the untrained and the finetuned models (same tokenizer, same prompts). "
            "What differs is how often step 2 is added: only when the model picks a function. Measured from the "
            "benchmark runs: mean tokens per request over the 100 quick-check requests, prompts only (not the "
            "tokens the model writes). The two-stage approaches make the same decisions, so they read the same "
            "prompts; `json+spec` differs from `cache+spec` only in its own written tokens.", "",
            table(["Model", "Approach", "Decision prompt", "Function chosen (step 2 added)", "Parameter prompt (mean, 0 when declined)",
                   "Total prompt"], rows), ""]


FIXED_SET = [  # (label, adapter suffix, mode, prompt kind)
    ("`full-json`, untrained", "", "full-json", "full-json"),
    ("two stage `cache+spec`, finetuned tools", "-lora-tools", "cache+spec", "two-stage"),
    ("two stage `cache+spec`, finetuned bfcl_s (no built-in tools in training)", "-lora-bfcl_s", "cache+spec", "two-stage"),
    ("two stage `cache+spec`, finetuned bfcl_f (no built-in tools in training)", "-lora-bfcl_f", "cache+spec", "two-stage"),
    ("**learned** (no function list, no parameter JSON), finetuned", "-lora-tools-learned", "learned", "learned"),
]


def fixed_set_section(tok, base: str) -> list[str]:
    """Fixed function set (built-in tools): learned functions vs listed functions, on data/eval.jsonl."""
    from toolflash.data import load
    from toolflash.model import TOOL_ORDER

    res = {sfx: read(f"outputs/eval/{base}{sfx}/results.json") for _, sfx, _, _ in FIXED_SET}
    if not any(res.values()):
        return []
    n_req = next(r["n"] for r in res.values() if r)
    exs = load("data/eval.jsonl")
    if n_req < len(exs):
        import random

        exs = random.Random(0).sample(exs, n_req)
    n = lambda t: len(encode(tok, t))  # noqa: E731
    tools = list(TOOL_ORDER)
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    fixed = lambda kind: n(build_prompt(tok, "Q", tools, full_json=kind == "full-json", learned=kind == "learned")  # noqa: E731
                           .split("Request:")[0] + "Request:")
    size = {
        "full-json": mean([n(build_prompt(tok, e.query, tools, full_json=True)) for e in exs]),
        "two-stage": mean([n(build_prompt(tok, e.query, tools))
                           + (n(params_turn(tok, e.tool)) if e.tool != "none" else 0) for e in exs]),
        "learned": mean([n(build_prompt(tok, e.query, tools, learned=True)) for e in exs]),
    }
    rows = []
    for label, sfx, mode, kind in FIXED_SET:
        r = res[sfx]
        if not r or mode not in r["modes"]:
            continue
        s = r["modes"][mode]["summary"]
        rows.append([label, f"{size[kind]:.0f}", str(fixed(kind)), pct(s["tool_accuracy"]),
                     pct(s["full_call_accuracy"]), pct(s["valid_rate"]), f"{s['median_seconds']:.3f} s",
                     f"{s['mean_forward_calls']:.1f}", f"{s['mean_positions']:.0f}"])
    return ["### Fixed function set: learned functions vs listed functions", "",
            f"The finetuning goal: a model trained on a specific set of functions doesn't need them in the prompt. "
            f"In the **learned** mode (`configs/tools.yaml --prompt learned`, `--mode learned`) the prompt is only an instruction "
            f"and the request; the model writes the function's name (scored over the known names), then the code "
            f"writes the JSON structure and the model the values, as in `cache+spec`. This only works on the "
            f"function set it was trained on, so it is tested on that set: {n_req} held-out requests from "
            f"`data/eval.jsonl` (`src/scripts/eval_local.py --limit 0`; calculator, get_weather, none; synthetic, "
            f"with question templates and cities not used in training). Steps: 175 for tools, 125 for bfcl_s, 237 "
            f"for bfcl_f; the learned adapter was trained earlier on 500 of the same tools examples (63 steps).", "",
            table(["Approach", "Prompt tokens per request", "Fixed part (cached once)", "Right function",
                   "Fully correct call", "Valid output", "Time per request (median)", "Model calls",
                   "Positions processed"], rows), "",
            "*Prompt tokens* = full prompt per request, mean (two stage: decision prompt plus the chosen function's "
            "parameter JSON when one is chosen). *Fixed part* = the part before the request, the same every time, "
            "computed once and reused; *positions processed* counts only what is new per request.", ""]


def scaling_section(tok) -> list[str]:
    """How prompt size grows with the number of functions N, from per-function costs over the BFCL functions."""
    exs = load_examples()
    fns = list({f["name"]: f for e in exs for f in e["functions"]}.values())
    specs = [schema.normalize(f) for f in fns]
    n = lambda t: len(encode(tok, t))  # noqa: E731
    med = statistics.median
    one = med([n(f"A. {schema.render(s)}\n") for s in specs])
    brief = med([n(f"A. {schema.brief(s)}\n") for s in specs])
    par = med([n(params_turn(tok, f)) for f in fns])
    q = sample(exs, QUICK_CHECK_PER_CATEGORY)
    fix1 = med([n(one_stage_prompt(tok, e["query"], ["none"])) for e in q])
    fix2 = med([n(build_prompt(tok, e["query"], ["none"])) for e in q])
    fixl = med([n(build_prompt(tok, e["query"], [], learned=True)) for e in q])
    rows = [[str(k), f"{fix1 + one * k:,.0f}", f"{fix2 + brief * k + par:,.0f}", f"{fixl:,.0f}"]
            for k in (1, 2, 4, 10, 25, 100)]
    return ["### Prompt size vs number of functions", "",
            f"Median cost per function over the {len(specs)} distinct BFCL `multiple`/`irrelevance` functions: "
            f"**{one:g} tokens** in the one-stage prompt (signature + parameter descriptions; `full-json` is the "
            f"same), **{brief:g} tokens** in the two-stage decision prompt (name + description), and **{par:g} "
            f"tokens** once for the chosen function's parameter JSON. Fixed part (instruction, chat markers, request): "
            f"{fix1:g} one stage, {fix2:g} two stage, {fixl:g} learned. So with N functions: one stage ≈ "
            f"{fix1:g} + {one:g}·N; two stage ≈ {fix2 + par:g} + {brief:g}·N; learned ≈ {fixl:g}, whatever N is.", "",
            table(["Functions N", "One stage / full-json", "Two stage (decision + parameters)",
                   "Learned (fixed set)"], rows), "",
            "Two stage is smaller from about 2 functions on; with 1 function the parameter JSON costs more than one "
            "signature line. Letters limit the two-stage list to 25 functions plus `none`. The learned prompt "
            "doesn't grow, but the model has to be retrained whenever a function is added or changed, and works "
            "only on the functions it was trained on.", ""]


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def bfcl_row(rows: list[dict], mode: str) -> list[str] | None:
    r = [x for x in rows if x["mode"] == mode]
    if not r:
        return None
    mu, ir = [x for x in r if x["category"] == "multiple"], [x for x in r if x["category"] == "irrelevance"]
    avg = lambda xs, k: sum(x[k] for x in xs) / len(xs)  # noqa: E731
    dr, ac = sum(x.get("drafted", 0) for x in r), sum(x.get("accepted", 0) for x in r)
    return [pct(avg(mu, "tool_ok")), pct(avg(mu, "call_ok")), pct(avg(mu, "valid")), pct(avg(ir, "call_ok")),
            f"{statistics.median(x['seconds'] for x in r):.3f} s", f"{statistics.mean(x['forward_calls'] for x in r):.1f}",
            f"{statistics.mean(x['positions'] for x in r):.0f}", f"{ac} / {dr} ({100 * ac / dr:.0f}%)" if dr else "–"]


def table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(out + ["| " + " | ".join(r) + " |" for r in rows])


def read(path: str):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


REPORT_BASES = ["qwen3.5-0.8b"]  # base models in the report
# (label, adapter folder suffix: "" = untrained base, mode)
APPROACHES = [
    ("full-json", "", "full-json"), ("multipass", "", "multipass"), ("cache", "", "cache"),
    ("cache+spec", "", "cache+spec"), ("json+spec", "", "json+spec"),
    ("cache+spec (finetuned tools)", "-lora-tools", "cache+spec"),
    ("json+spec (finetuned tools)", "-lora-tools", "json+spec"),
    ("cache+spec (finetuned bfcl_s)", "-lora-bfcl_s", "cache+spec"),
    ("json+spec (finetuned bfcl_s)", "-lora-bfcl_s", "json+spec"),
    ("cache+spec (finetuned bfcl_f)", "-lora-bfcl_f", "cache+spec"),
    ("json+spec (finetuned bfcl_f)", "-lora-bfcl_f", "json+spec"),
]
FINETUNES = [  # (label, adapter suffix, config, data)
    ("finetuned tools", "-lora-tools", "configs/tools.yaml",
     "1,400 examples for your tools (now the built-in calculator, get_weather, none: data/train.jsonl)"),
    ("finetuned bfcl_s", "-lora-bfcl_s", "configs/bfcl_s.yaml",
     "BFCL small: 600 BFCL live requests with a fitting function + 400 where none fits"),
    ("finetuned bfcl_f", "-lora-bfcl_f", "configs/bfcl_f.yaml",
     "BFCL full: all 1,072 + 827 remaining BFCL live requests"),
]


def training_rows(base: str) -> list[list[str]]:
    """Per adapter, from its history.json: steps, training loss, held-out loss and KL to the base model."""
    rows = []
    for label, sfx, cfg, data in FINETUNES:
        h = read(f"outputs/{base}{sfx}/history.json")
        if not isinstance(h, dict) or not h.get("eval"):
            rows.append([label, f"`{cfg}`", data, "–", "–", "–", "–"])
            continue
        tr, ev = h["train"], h["eval"]
        rows.append([label, f"`{cfg}`", data, str(ev[-1]["step"]),
                     f"{tr[0]['loss']:.3f} → {tr[-1]['loss']:.3f}" if tr else "–",
                     f"{ev[0]['eval_loss']:.3f} → {ev[-1]['eval_loss']:.3f}", f"{ev[-1]['eval_kl']:.3f}"])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bases", nargs="+", default=REPORT_BASES,
                    help=f"base short names to include (default: {' '.join(REPORT_BASES)})")
    ap.add_argument("--readme", default="README.md")
    a = ap.parse_args()
    from transformers import AutoTokenizer

    bases = [b for b in a.bases if Path(f"outputs/bfcl/{b}/quick_check.json").exists()]
    reqs = [(e["query"], e["functions"] + ["none"], next(iter(e["gold"])) if e["gold"] else "none")
            for e in sample(load_examples(), QUICK_CHECK_PER_CATEGORY)]

    L = [f"*Generated by `src/scripts/make_report.py` on {datetime.date.today()}. Base models: "
         + ", ".join(f"[{models.hf_id(b)}](https://huggingface.co/{models.hf_id(b)})" for b in bases)
         + ". float32, Apple MPS. LoRA adapters (rank 16, PyTorch, 1 epoch, batch 8, lr 3e-4):*", "",
         table(["Adapter", "Config", "Training data", "Steps", "Training loss (first → last log)",
                "Held-out loss (start → end)", "KL to base (end)"], training_rows(bases[0])), "",
         "*Held-out*: `data/eval.jsonl` (60 requests) for tools, `data/eval_bfcl.jsonl` (100 BFCL live requests "
         "not used for training) for bfcl_s and bfcl_f. Loss = cross-entropy per answer token. *KL to base* = "
         "KL(fine-tuned ‖ base) per answer token on the held-out requests: how far training moved the answer "
         "distribution from the untrained model (0 at the start). Logged during training in each adapter's "
         "`history.json`.", ""]
    L += ["### Approaches", "", table(["Approach", "Model", "Function decision", "Parameter JSON"], [
        ["`full-json`", "base", "model writes the function name", "model writes all of it"],
        ["`multipass`", "base", "letter scored, two-stage prompt", "code writes structure, model fills values; fresh pass per step"],
        ["`cache`", "base", "letter scored, two-stage prompt", "same as multipass, one cache: only new tokens"],
        ["`cache+spec`", "base", "letter scored, two-stage prompt", "same as cache + values guessed from the query"],
        ["`json+spec`", "base", "letter scored, two-stage prompt", "model writes the JSON; structure and values guessed"],
        ["`cache+spec` (finetuned …)", "LoRA", "letter scored, two-stage prompt", "same as cache+spec"],
        ["`json+spec` (finetuned …)", "LoRA", "letter scored, two-stage prompt", "same as json+spec"],
    ]), ""]

    rows = []
    for b in bases:
        s = prompt_sizes(AutoTokenizer.from_pretrained(models.hf_id(b)), reqs)
        rows.append([b, f"{s['one']:g} ({s['one_range'][0]}–{s['one_range'][1]})",
                     f"{s['dec']:g} ({s['dec_range'][0]}–{s['dec_range'][1]})", f"{s['par']:g}", f"{s['tot']:g}",
                     f"{100 * (1 - s['dec'] / s['one']):.0f}% smaller"])
    L += ["### Prompt size: one stage vs two stage", "",
          f"Median tokens per request over the {2 * QUICK_CHECK_PER_CATEGORY} quick-check requests, with each model's tokenizer. *One stage* = "
          "every function's full signature and parameter descriptions in one prompt (the earlier format). "
          "*Two stage* = decision prompt with names and descriptions only, then the chosen function's parameter JSON "
          "(added only when a function is chosen).", "",
          table(["Tokenizer", "One stage", "Two stage: decision", "Two stage: parameters", "Two stage: total",
                 "Decision prompt vs one stage"], rows), ""]
    L += prompt_example(AutoTokenizer.from_pretrained(models.hf_id(bases[0])))
    for b in bases:
        L += prompt_read(AutoTokenizer.from_pretrained(models.hf_id(b)), b)

    hdr = ["Model", "Approach", "Right function (multiple)", "Fully correct call (multiple)",
           "Valid output (multiple)", "Declines correctly (irrelevance)", "Time per request (median)",
           "Model calls", "Positions", "Guessed tokens accepted"]
    rows = []
    for b in bases:
        for label, suffix, mode in APPROACHES:
            r = bfcl_row(read(f"outputs/bfcl/{b}{suffix}/quick_check.json") or [], mode)
            if r:
                rows.append([b, f"`{label}`"] + r)
    L += ["### Benchmark: BFCL quick check", "",
          f"`src/scripts/benchmark_bfcl.py --quick-check`: {2 * QUICK_CHECK_PER_CATEGORY} fixed BFCL v3 requests, "
          f"{QUICK_CHECK_PER_CATEGORY} `multiple` (2–4 candidate functions, one is right) and "
          f"{QUICK_CHECK_PER_CATEGORY} `irrelevance` (no function fits; right answer `none`). These functions "
          "were never seen in training: requests sharing a function or a query with them are excluded from the "
          "BFCL training data.", "", table(hdr, rows), "",
          "*Positions* = token positions the model processes per request; *valid* = parsed and schema-valid. With "
          f"{QUICK_CHECK_PER_CATEGORY} requests per category one request is {100 // QUICK_CHECK_PER_CATEGORY} points.", ""]

    for b in bases:
        L += fixed_set_section(AutoTokenizer.from_pretrained(models.hf_id(b)), b)
        L += scaling_section(AutoTokenizer.from_pretrained(models.hf_id(b)))

    text = "\n".join(L)
    Path("outputs/report.md").write_text("# Results\n\n" + text + "\n")
    readme = Path(a.readme).read_text()
    if START in readme and END in readme:
        pre, rest = readme.split(START, 1)
        Path(a.readme).write_text(pre + START + "\n" + text + "\n" + END + rest.split(END, 1)[1])
        print("updated", a.readme)
    print("wrote outputs/report.md")


if __name__ == "__main__":
    main()
