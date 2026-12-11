"""Mixed training data: the built-in tools plus real, varied function lists from BFCL's `live` categories.

The base training data only ever shows the same two tools, so the model never learns to decline when a list of
unfamiliar functions has no fit (BFCL `irrelevance`). This adds:
  - positives from BFCL live_simple + live_multiple: the request's own functions, the gold function and arguments
    (the first accepted value of each argument; single-call answers only, checked against the schema)
  - negatives from BFCL live_irrelevance: none of the request's functions fits, target `none`

The benchmark uses BFCL `multiple` and `irrelevance`. Requests that share a function name or a query with those
are dropped, so the benchmark's functions stay unseen. BFCL `simple` is not used: most of it shares functions and
queries with `multiple`.

Run:  uv run python scripts/build_mix_data.py [--n-builtin 400 --n-pos 600 --n-neg 400]  -> data/train_mix.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from benchmark_bfcl import DATA, REPO, read_jsonl  # noqa: E402

from tool_caller import schema  # noqa: E402
from tool_caller.data import ToolExample, load, save  # noqa: E402
from tool_caller.model import answer_segments  # noqa: E402

SOURCES = ["BFCL_v3_live_simple.json", "possible_answer/BFCL_v3_live_simple.json", "BFCL_v3_live_multiple.json",
           "possible_answer/BFCL_v3_live_multiple.json", "BFCL_v3_live_irrelevance.json"]
TEST = ["BFCL_v3_multiple.json", "BFCL_v3_irrelevance.json"]
MAX_FUNCTIONS = 25  # letters A-Z, one is `none`


def fetch(files: list[str]) -> None:
    from huggingface_hub import hf_hub_download

    DATA.mkdir(parents=True, exist_ok=True)
    for f in files:
        out = DATA / f.replace("/", "_")
        if not out.exists():
            out.write_bytes(Path(hf_hub_download(REPO, f, repo_type="dataset")).read_bytes())


def query_of(r: dict) -> str:
    return "\n".join(m["content"] for m in r["question"][0] if m["role"] == "user")


def pick(accepted):
    """First accepted value of a BFCL answer entry ("" = may be omitted); nested dicts resolved the same way."""
    if not isinstance(accepted, list):  # nested values are sometimes given directly, not as a list of options
        return accepted
    v = next((x for x in accepted if x != ""), "")
    if isinstance(v, dict):
        return {k: p for k, vv in v.items() if (p := pick(vv)) != ""}
    return v


def positives(name: str, test_fns: set, test_q: set) -> list[ToolExample]:
    gold = {r["id"]: r["ground_truth"] for r in read_jsonl(DATA / f"possible_answer_{name}")}
    out = []
    for r in read_jsonl(DATA / name):
        q, gt = query_of(r), gold.get(r["id"], [])
        if (len(gt) != 1 or len(r["question"]) != 1 or q in test_q or len(r["function"]) > MAX_FUNCTIONS
                or any(f["name"] in test_fns for f in r["function"])):
            continue
        fname, accepted = next(iter(gt[0].items()))
        fn = next((f for f in r["function"] if f["name"] == fname), None)
        if fn is None:
            continue
        args = {k: p for k, v in accepted.items() if (p := pick(v)) != ""}
        try:
            spec = schema.normalize(fn)
            if schema.validate(spec, args):
                continue
            answer_segments(spec, args)
        except Exception:  # noqa: BLE001  (unsupported schema)
            continue
        out.append(ToolExample(q, fname, args, name.replace("BFCL_v3_", "").replace(".json", ""), r["function"]))
    return out


def negatives(test_fns: set, test_q: set) -> list[ToolExample]:
    out = []
    for r in read_jsonl(DATA / "BFCL_v3_live_irrelevance.json"):
        q = query_of(r)
        if (len(r["question"]) != 1 or not q.strip() or q in test_q or not r["function"]
                or len(r["function"]) > MAX_FUNCTIONS or any(f["name"] in test_fns for f in r["function"])):
            continue
        try:
            [schema.normalize(f) for f in r["function"]]
        except Exception:  # noqa: BLE001
            continue
        out.append(ToolExample(q, "none", {}, "live_irrelevance", r["function"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-builtin", type=int, default=400, help="examples from data/train.jsonl (built-in tools)")
    ap.add_argument("--n-pos", type=int, default=600, help="BFCL live examples where a function fits")
    ap.add_argument("--n-neg", type=int, default=400, help="BFCL live examples where no function fits")
    ap.add_argument("--out", default="data/train_mix.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    fetch(SOURCES + TEST)
    test_fns = {f["name"] for t in TEST for r in read_jsonl(DATA / t) for f in r["function"]}
    test_q = {query_of(r) for t in TEST for r in read_jsonl(DATA / t)}

    rng = random.Random(a.seed)
    pos = positives("BFCL_v3_live_simple.json", test_fns, test_q) + positives("BFCL_v3_live_multiple.json", test_fns, test_q)
    neg = negatives(test_fns, test_q)
    print(f"available: {len(pos)} positives, {len(neg)} negatives")
    mix = (rng.sample(load("data/train.jsonl"), a.n_builtin) + rng.sample(pos, min(a.n_pos, len(pos)))
           + rng.sample(neg, min(a.n_neg, len(neg))))
    rng.shuffle(mix)
    save(mix, a.out)
    print(f"saved {len(mix)} examples to {a.out}:", dict(Counter(e.kind if e.functions else "built-in" for e in mix)))


if __name__ == "__main__":
    main()
