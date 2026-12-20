"""In-domain evaluation of several decoding modes on the built-in tools (calculator, get_weather, none).

Uses data/eval.jsonl (synthetic, `toolflash build-data`), the same fixed sample of requests for every mode.
The tool set is the same for every request, so the cache modes reuse the cached fixed prompt (as in deployment).

Run:  uv run python src/scripts/eval_local.py --model qwen3-0.6b                 # untrained base model
      uv run python src/scripts/eval_local.py --model outputs/qwen3-0.6b-lora    # LoRA adapter
      options: [--modes ...] [--limit 100] [--dtype float32|bfloat16]; results in outputs/eval/<model>/results.json
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from toolflash import models
from toolflash.data import load
from toolflash.evaluate import evaluate
from toolflash.model import MODES, ToolCaller


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="base short name, HF id or adapter folder (default: default base)")
    ap.add_argument("--modes", nargs="+", default=MODES, choices=MODES)
    ap.add_argument("--data", default="data/eval.jsonl")
    ap.add_argument("--limit", type=int, default=100, help="requests (fixed sample; 0 = all)")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--out")
    a = ap.parse_args()
    a.model = a.model or models.default_base()
    a.out = a.out or f"outputs/eval/{models.short_name(a.model)}/results.json"

    examples = load(a.data)
    if a.limit:
        examples = random.Random(0).sample(examples, min(a.limit, len(examples)))
    if not examples:
        raise SystemExit(f"no examples found in {a.data}")
    torch.set_grad_enabled(False)
    tc = ToolCaller.load(a.model)
    if a.dtype == "float32":
        tc.model = tc.model.float()
    for m in a.modes:  # warm up every code path
        tc.call(examples[0].query, mode=m)

    out = {}
    for m in a.modes:
        tc.reset_prefix_cache()  # each mode builds its own prompt cache
        out[m] = evaluate(tc, examples, verbose=False, mode=m)
        s = out[m]["summary"]
        print(f"{m:11} tool {s['tool_accuracy']:.1%}  call {s['full_call_accuracy']:.1%}  valid {s['valid_rate']:.1%}"
              f"  | {s['median_seconds']:.3f}s  calls {s['mean_forward_calls']}  positions {s['mean_positions']}"
              f"  accepted {s['accepted']}/{s['drafted']}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"model": a.model, "n": len(examples), "modes": out}, indent=1, ensure_ascii=False))
    print("saved", a.out)


if __name__ == "__main__":
    main()
