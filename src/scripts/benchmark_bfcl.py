"""Benchmark the five approaches on the Berkeley Function Calling Leaderboard (BFCL v3), untrained base model.

Categories:
  multiple     200 requests, 2-4 candidate functions each; exactly one is right (tests the function decision
               and the arguments)
  irrelevance  240 requests where none of the given functions fits (tests declining: the `none` option)

Every request gets its functions plus `none`. Scoring is a simplified version of BFCL's AST checker: the right
function, no unknown arguments, every gold argument matching one of its accepted values (strings compared
case-insensitively, ignoring spaces and punctuation; ints accepted for floats), and an optional argument only
left out where the gold answer allows it.

Run:  uv run python src/scripts/benchmark_bfcl.py --quick-check     # 50 + 50 requests
      uv run python src/scripts/benchmark_bfcl.py                   # all 440 requests, ~25 min
      options: [--model qwen3-0.6b | qwen3.5-0.8b | <HF id> | outputs/<base>-lora] [--limit N] [--modes ...]
               [--dtype ...]; results in outputs/bfcl/<model>/
Writes outputs/bfcl/results.json and prints the summary tables.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import time
from pathlib import Path

import torch

from toolflash import models
from toolflash.model import MODES, ToolCaller
from toolflash.tools import NONE

REPO = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
QUICK_CHECK_PER_CATEGORY = 50  # quick check: 50 `multiple` + 50 `irrelevance` requests
FILES = ["BFCL_v3_multiple.json", "possible_answer/BFCL_v3_multiple.json", "BFCL_v3_irrelevance.json"]
DATA = Path("data/bfcl")


def download() -> None:
    """Fetch the BFCL files from the Hugging Face dataset repo (once; kept in data/bfcl)."""
    from huggingface_hub import hf_hub_download

    DATA.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        out = DATA / f.replace("/", "_")
        if not out.exists():
            out.write_bytes(Path(hf_hub_download(REPO, f, repo_type="dataset")).read_bytes())


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sample(exs: list[dict], limit: int) -> list[dict]:
    """Fixed sample of `limit` requests per category (the quick check uses QUICK_CHECK_PER_CATEGORY)."""
    rng = random.Random(0)
    return [e for c in ("multiple", "irrelevance") for e in rng.sample([x for x in exs if x["category"] == c], limit)]


def load_examples() -> list[dict]:
    download()
    gold = {r["id"]: r["ground_truth"][0] for r in read_jsonl(DATA / "possible_answer_BFCL_v3_multiple.json")}
    exs = []
    for cat, f in [("multiple", "BFCL_v3_multiple.json"), ("irrelevance", "BFCL_v3_irrelevance.json")]:
        for r in read_jsonl(DATA / f):
            query = "\n".join(m["content"] for m in r["question"][0] if m["role"] == "user")
            exs.append({"id": r["id"], "category": cat, "query": query, "functions": r["function"],
                        "gold": gold.get(r["id"])})
    return exs


# ---- scoring -------------------------------------------------------------------------------------------

def _norm(s: str) -> str:
    return re.sub(r"[ ,./\-_*^'\"]", "", s).lower()


def _eq(pred, gold) -> bool:
    if isinstance(gold, bool) or isinstance(pred, bool):
        return isinstance(pred, bool) and isinstance(gold, bool) and pred == gold
    if isinstance(gold, (int, float)):
        return isinstance(pred, (int, float)) and float(pred) == float(gold)
    if isinstance(gold, str):
        return isinstance(pred, str) and _norm(pred) == _norm(gold)
    if isinstance(gold, (list, tuple)):
        return isinstance(pred, (list, tuple)) and len(pred) == len(gold) and all(map(_eq, pred, gold))
    if isinstance(gold, dict):
        if not isinstance(pred, dict):
            return False
        for k, acc in gold.items():
            acc = acc if isinstance(acc, list) else [acc]
            if k not in pred:
                if "" not in acc:
                    return False
            elif not any(_eq(pred[k], a) for a in acc if a != ""):
                return False
        return set(pred) <= set(gold)
    return pred == gold


def call_correct(call, gold: dict) -> bool:
    (name, params), = gold.items()
    args = call.arguments if isinstance(call.arguments, dict) else {}
    if call.tool != name or not set(args) <= set(params):
        return False
    for p, acc in params.items():
        if p not in args:
            if "" not in acc:
                return False
        elif not any(_eq(args[p], a) for a in acc if a != ""):
            return False
    return True


# ---- run -----------------------------------------------------------------------------------------------

def sync(tc):
    if tc.device.type == "mps":
        torch.mps.synchronize()
    elif tc.device.type == "cuda":
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None,
                    help=f"base short name ({', '.join(models.BASE_MODELS)}), HF id, or adapter folder; "
                         f"default: $TOOL_CALLER_BASE, else {models.DEFAULT_BASE}")
    ap.add_argument("--limit", type=int, default=0, help="requests per category (0 = all)")
    ap.add_argument("--quick-check", action="store_true",
                    help="quick check: a fixed sample of 50 requests per category (100 total), "
                         "saved to outputs/bfcl/<model>/quick_check.json")
    ap.add_argument("--modes", nargs="+", default=MODES)
    ap.add_argument("--out", help="default: outputs/bfcl/<model>/results.json (quick_check.json with --quick-check)")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"],
                    help="float32 makes the speculative modes token-for-token exact (bfloat16 rounding can flip "
                         "uncertain tokens of an untrained model)")
    a = ap.parse_args()
    a.model = a.model or models.default_base()
    if a.quick_check:
        a.limit = a.limit or QUICK_CHECK_PER_CATEGORY
    a.out = a.out or f"outputs/bfcl/{models.short_name(a.model)}/{'quick_check' if a.quick_check else 'results'}.json"

    exs = load_examples()
    if a.limit:
        exs = sample(exs, a.limit)
    tc = ToolCaller.load(a.model)
    if a.dtype == "float32":
        tc.model = tc.model.float()
    torch.set_grad_enabled(False)
    for m in a.modes:  # warm up every code path
        tc.call(exs[0]["query"], exs[0]["functions"] + [NONE], mode=m)

    rows = []
    t_start = time.time()
    for n, e in enumerate(exs):
        tools = e["functions"] + [NONE]
        for m in a.modes:
            tc.reset_prefix_cache()  # every BFCL request has its own functions: no mode may reuse another's prompt
            sync(tc)
            t0 = time.perf_counter()
            c = tc.call(e["query"], tools, mode=m)
            sync(tc)
            dt = time.perf_counter() - t0
            gold_tool = next(iter(e["gold"])) if e["gold"] else NONE
            rows.append({
                "id": e["id"], "category": e["category"], "mode": m, "seconds": round(dt, 4),
                "tool": c.tool, "gold_tool": gold_tool, "tool_ok": c.tool == gold_tool,
                "call_ok": (c.tool == NONE) if e["category"] == "irrelevance" else call_correct(c, e["gold"]),
                "valid": c.valid, "errors": c.errors, "arguments": c.arguments, "text": c.text,
                "tool_confidence": c.tool_confidence, **c.stats})
        if n % 20 == 0:
            print(f"{n + 1}/{len(exs)} requests, {time.time() - t_start:.0f}s", flush=True)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=1, ensure_ascii=False, default=str))
    summarize(rows, a.modes)


def summarize(rows: list[dict], modes: list[str]) -> None:
    n = len({x["id"] for x in rows})
    print(f"\nBFCL v3, {n} requests, model output scored per mode")
    hdr = "mode        multiple:tool  multiple:call  valid  irrelevance  | time(med)  calls  positions  gen.tok  accepted"
    print(hdr)
    for m in modes:
        r = [x for x in rows if x["mode"] == m]
        mu = [x for x in r if x["category"] == "multiple"]
        ir = [x for x in r if x["category"] == "irrelevance"]
        pct = lambda xs, k: 100 * sum(x[k] for x in xs) / max(len(xs), 1)  # noqa: E731
        dr, ac = sum(x.get("drafted", 0) for x in r), sum(x.get("accepted", 0) for x in r)
        gen = [x["generated_tokens"] for x in r if "generated_tokens" in x]
        print(f"{m:11} {pct(mu, 'tool_ok'):12.1f}% {pct(mu, 'call_ok'):12.1f}% {pct(mu, 'valid'):5.1f}% "
              f"{pct(ir, 'call_ok'):10.1f}%  | {statistics.median(x['seconds'] for x in r):7.3f}s "
              f"{statistics.mean(x['forward_calls'] for x in r):6.1f} {statistics.mean(x['positions'] for x in r):9.0f} "
              f"{statistics.mean(gen) if gen else 0:8.1f}  {f'{ac}/{dr}' if dr else '-'}")
    print("\nper category: median time / mean calls")
    for cat in ("multiple", "irrelevance"):
        print(" ", cat, "  ".join(
            f"{m} {statistics.median(x['seconds'] for x in rows if x['mode'] == m and x['category'] == cat):.3f}s/"
            f"{statistics.mean(x['forward_calls'] for x in rows if x['mode'] == m and x['category'] == cat):.1f}"
            for m in modes))


if __name__ == "__main__":
    main()
