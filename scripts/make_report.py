"""Build the results report from saved runs: outputs/report.md, and the generated block of README.md.

Reads outputs/bfcl/<model>/quick_check.json (scripts/benchmark_bfcl.py --quick-check) for the report's base models
(REPORT_BASES) and their LoRA adapters, into one benchmark table, and measures one-stage vs two-stage prompt sizes on the
same requests with each model's tokenizer.

Run:  uv run python scripts/make_report.py [--bases qwen3.5-0.8b ...]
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

from tool_caller import models, schema  # noqa: E402
from tool_caller.common import LETTERS  # noqa: E402
from tool_caller.model import build_prompt, encode, params_turn  # noqa: E402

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
    ("cache+spec (finetuned)", "-lora", "cache+spec"), ("json+spec (finetuned)", "-lora", "json+spec"),
    ("cache+spec (finetuned longer)", "-lora-long", "cache+spec"),
    ("json+spec (finetuned longer)", "-lora-long", "json+spec"),
    ("cache+spec (finetuned mixed)", "-lora-mix", "cache+spec"),
    ("json+spec (finetuned mixed)", "-lora-mix", "json+spec"),
]
FINETUNES = [  # (label, adapter suffix, config, data)
    ("finetuned", "-lora", "configs/smoke.yaml", "500 built-in examples (calculator, get_weather, none), 63 steps"),
    ("finetuned longer", "-lora-long", "configs/long.yaml", "1,400 built-in examples, 175 steps"),
    ("finetuned mixed", "-lora-mix", "configs/mix.yaml",
     "400 built-in + 600 BFCL live with a fitting function + 400 BFCL live where none fits "
     "(scripts/build_mix_data.py), 175 steps"),
]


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

    L = [f"*Generated by `scripts/make_report.py` on {datetime.date.today()}. Base models: "
         + ", ".join(f"[{models.hf_id(b)}](https://huggingface.co/{models.hf_id(b)})" for b in bases)
         + ". float32, Apple MPS. LoRA adapters (rank 16, PyTorch):*", "",
         table(["Adapter", "Config", "Training data"], [[l, f"`{c}`", d] for l, _, c, d in FINETUNES]), ""]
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

    hdr = ["Model", "Approach", "Right function (multiple)", "Fully correct call (multiple)",
           "Valid output (multiple)", "Declines correctly (irrelevance)", "Time per request (median)",
           "Model calls", "Positions", "Guessed tokens accepted"]
    rows = []
    for b in bases:
        for label, suffix, mode in APPROACHES:
            r = bfcl_row(read(f"outputs/bfcl/{b}{'-lora' + suffix[5:] if suffix else ''}/quick_check.json") or [], mode)
            if r:
                rows.append([b, f"`{label}`"] + r)
    L += ["### Benchmark: BFCL quick check", "",
          f"`scripts/benchmark_bfcl.py --quick-check`: {2 * QUICK_CHECK_PER_CATEGORY} fixed BFCL v3 requests, "
          f"{QUICK_CHECK_PER_CATEGORY} `multiple` (2–4 candidate functions, one is right) and "
          f"{QUICK_CHECK_PER_CATEGORY} `irrelevance` (no function fits; right answer `none`). These functions "
          "were never seen in training: requests sharing a function or a query with them are excluded from the "
          "mixed training data.", "", table(hdr, rows), "",
          "*Positions* = token positions the model processes per request; *valid* = parsed and schema-valid. With "
          f"{QUICK_CHECK_PER_CATEGORY} requests per category one request is {100 // QUICK_CHECK_PER_CATEGORY} points.", ""]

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
