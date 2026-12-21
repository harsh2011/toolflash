"""Benchmark the decoding approaches on the Berkeley Function Calling Leaderboard (BFCL v3).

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
from toolflash.common import sync_device
from toolflash.model import MODES, ToolCaller
from toolflash.tools import NONE

BFCL_MODES = [m for m in MODES if m != "learned"]  # learned mode only works on its trained fixed tool set

REPO = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
QUICK_CHECK_PER_CATEGORY = 50  # quick check: 50 `multiple` + 50 `irrelevance` requests
# category -> (question file, gold-answer file or None). The quick check uses the first two.
CATEGORIES = {
    "multiple": ("BFCL_v3_multiple.json", "possible_answer/BFCL_v3_multiple.json"),
    "irrelevance": ("BFCL_v3_irrelevance.json", None),
    "simple": ("BFCL_v3_simple.json", "possible_answer/BFCL_v3_simple.json"),
    "live_simple": ("BFCL_v3_live_simple.json", "possible_answer/BFCL_v3_live_simple.json"),
    "live_multiple": ("BFCL_v3_live_multiple.json", "possible_answer/BFCL_v3_live_multiple.json"),
    "java": ("BFCL_v3_java.json", "possible_answer/BFCL_v3_java.json"),
    "javascript": ("BFCL_v3_javascript.json", "possible_answer/BFCL_v3_javascript.json"),
    "live_irrelevance": ("BFCL_v3_live_irrelevance.json", None),
}
# every BFCL v3 category a single call can answer (not: parallel*, multi_turn*, and the executable / rest / sql
# sets, which are not part of the AST leaderboard)
ALL_CATEGORIES = ["simple", "java", "javascript", "multiple", "live_simple", "live_multiple", "irrelevance",
                  "live_irrelevance"]
DEFAULT_CATEGORIES = ["multiple", "irrelevance"]
FILES = sorted({f for pair in CATEGORIES.values() for f in pair if f})
DATA = Path("data/bfcl")


def download(files: list[str] = FILES) -> None:
    """Fetch the BFCL files from the Hugging Face dataset repo (once; kept in data/bfcl)."""
    from huggingface_hub import hf_hub_download

    DATA.mkdir(parents=True, exist_ok=True)
    for f in files:
        out = DATA / f.replace("/", "_")
        if not out.exists():
            out.write_bytes(Path(hf_hub_download(REPO, f, repo_type="dataset")).read_bytes())


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sample(exs: list[dict], limit: int) -> list[dict]:
    """Fixed sample of `limit` requests per category (the quick check uses QUICK_CHECK_PER_CATEGORY)."""
    rng = random.Random(0)
    cats = [c for c in CATEGORIES if any(x["category"] == c for x in exs)]
    cats.sort(key=lambda c: (c not in DEFAULT_CATEGORIES, DEFAULT_CATEGORIES.index(c) if c in DEFAULT_CATEGORIES else 0))
    return [e for c in cats for e in rng.sample([x for x in exs if x["category"] == c], limit)]


def load_examples(categories: list[str] | None = None) -> list[dict]:
    download()
    exs = []
    for cat in categories or DEFAULT_CATEGORIES:
        f, gf = CATEGORIES[cat]
        gold = {r["id"]: r["ground_truth"][0] for r in read_jsonl(DATA / gf.replace("/", "_"))} if gf else {}
        # upstream typo: question `live_multiple_1052-79-0` has its answer filed as `live_multiple_1052-279-0`,
        # so fall back to the leading `<category>_<number>` of the id
        by_prefix = {k.split("-")[0]: v for k, v in gold.items()}
        for r in read_jsonl(DATA / f):
            query = "\n".join(m["content"] for m in r["question"][0] if m["role"] == "user")
            exs.append({"id": r["id"], "category": cat, "query": query, "functions": r["function"],
                        "gold": gold.get(r["id"]) or by_prefix.get(r["id"].split("-")[0])})
    return exs


def is_irrelevance(category: str) -> bool:
    """irrelevance / live_irrelevance: no function fits, the right answer is to call none."""
    return category.endswith("irrelevance")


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None,
                    help=f"base short name ({', '.join(models.BASE_MODELS)}), HF id, or adapter folder; "
                         f"default: $TOOL_CALLER_BASE, else {models.DEFAULT_BASE}")
    ap.add_argument("--limit", type=int, default=0, help="requests per category (0 = all)")
    ap.add_argument("--categories", nargs="+", default=DEFAULT_CATEGORIES, choices=list(CATEGORIES) + ["all"],
                    help="BFCL categories to run (default: multiple irrelevance; `all`: " + " ".join(ALL_CATEGORIES) + ")")
    ap.add_argument("--quick-check", action="store_true",
                    help="quick check: a fixed sample of 50 requests per category (100 total), "
                         "saved to outputs/bfcl/<model>/quick_check.json")
    ap.add_argument("--modes", nargs="+", default=BFCL_MODES, choices=BFCL_MODES)
    ap.add_argument("--out", help="default: outputs/bfcl/<model>/results.json (quick_check.json with --quick-check)")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"],
                    help="float32 makes the speculative modes token-for-token exact (bfloat16 rounding can flip "
                         "uncertain tokens of an untrained model)")
    ap.add_argument("--resume", action="store_true",
                    help="continue a run that stopped: keep the rows already saved in --out and skip those requests")
    a = ap.parse_args()
    a.model = a.model or models.default_base()
    if a.quick_check:
        a.limit = a.limit or QUICK_CHECK_PER_CATEGORY
    a.out = a.out or f"outputs/bfcl/{models.short_name(a.model)}/{'quick_check' if a.quick_check else 'results'}.json"

    if "all" in a.categories:
        a.categories = ALL_CATEGORIES
    exs = load_examples(a.categories)
    if a.limit:
        exs = sample(exs, a.limit)
    missing = [e["id"] for e in exs if e["gold"] is None and not is_irrelevance(e["category"])]
    if missing:
        raise SystemExit(f"no gold answer for {len(missing)} requests, e.g. {missing[:3]}")
    rows = json.loads(Path(a.out).read_text()) if a.resume and Path(a.out).exists() else []
    seen = {(x["id"], x["mode"]) for x in rows}
    done = {e["id"] for e in exs if all((e["id"], m) in seen for m in a.modes)}
    total = len(exs)
    exs = [e for e in exs if e["id"] not in done]
    print(f"{len(done)} requests already done, {len(exs)} to run", flush=True)
    if not exs:
        summarize(rows, a.modes)
        return
    tc = ToolCaller.load(a.model)
    if a.dtype == "float32":
        tc.model = tc.model.float()
    torch.set_grad_enabled(False)
    for m in a.modes:  # warm up every code path
        tc.call(exs[0]["query"], exs[0]["functions"] + [NONE], mode=m)

    t_start = time.time()
    for n, e in enumerate(exs):
        tools = e["functions"] + [NONE]
        for m in a.modes:
            tc.reset_prefix_cache()  # every BFCL request has its own functions: no mode may reuse another's prompt
            sync_device(tc.device)
            t0 = time.perf_counter()
            try:
                c = tc.call(e["query"], tools, mode=m)
            except Exception as ex:  # noqa: BLE001 - e.g. more functions than letters (two-stage lists hold 25 + none)
                sync_device(tc.device)
                gold_tool = next(iter(e["gold"])) if e["gold"] else NONE
                rows.append({"id": e["id"], "category": e["category"], "mode": m, "seconds": round(time.perf_counter() - t0, 4),
                             "tool": NONE, "gold_tool": gold_tool, "tool_ok": False, "call_ok": False, "valid": False,
                             "errors": [f"{type(ex).__name__}: {ex}"], "arguments": {}, "text": "", "tool_confidence": 0.0,
                             "forward_calls": 0, "positions": 0, "failed": True})
                continue
            sync_device(tc.device)
            dt = time.perf_counter() - t0
            gold_tool = next(iter(e["gold"])) if e["gold"] else NONE
            rows.append({
                "id": e["id"], "category": e["category"], "mode": m, "seconds": round(dt, 4),
                "tool": c.tool, "gold_tool": gold_tool, "tool_ok": c.tool == gold_tool,
                "call_ok": (c.tool == NONE) if is_irrelevance(e["category"]) else call_correct(c, e["gold"]),
                "valid": c.valid, "errors": c.errors, "arguments": c.arguments, "text": c.text,
                "tool_confidence": c.tool_confidence, **c.stats})
        if n % 20 == 0:
            print(f"{len(done) + n + 1}/{total} requests, {time.time() - t_start:.0f}s", flush=True)
        if n % 200 == 199:  # partial results survive a crash
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(rows, ensure_ascii=False, default=str))

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=1, ensure_ascii=False, default=str))
    summarize(rows, a.modes)


def _pct(xs: list[dict], key: str) -> float:
    return 100 * sum(x[key] for x in xs) / max(len(xs), 1)


def summarize(rows: list[dict], modes: list[str]) -> None:
    n = len({x["id"] for x in rows})
    cats = [c for c in CATEGORIES if any(x["category"] == c for x in rows)]
    print(f"\nBFCL v3, {n} requests, model output scored per mode (right function / fully correct call; "
          f"irrelevance: declined)")
    print(f"{'mode':11}" + "".join(f"{c:>22}" for c in cats) + "   time(med)  calls")
    for m in modes:
        r = [x for x in rows if x["mode"] == m]
        if not r:
            continue
        cells = []
        for c in cats:
            xs = [x for x in r if x["category"] == c]
            cells.append(f"{_pct(xs, 'call_ok'):.1f}%" if is_irrelevance(c)
                         else f"{_pct(xs, 'tool_ok'):.1f}% / {_pct(xs, 'call_ok'):.1f}%")
        print(f"{m:11}" + "".join(f"{x:>22}" for x in cells) +
              f"   {statistics.median(x['seconds'] for x in r):7.3f}s {statistics.mean(x['forward_calls'] for x in r):6.1f}")


if __name__ == "__main__":
    main()
