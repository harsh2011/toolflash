"""Evaluation of tool choice and generated arguments."""

from __future__ import annotations

import statistics
import time

import torch

from .common import ece
from .data import EVAL_ONLY_CITIES, ToolExample
from .tools import NONE, safe_eval


def args_correct(ex: ToolExample, args: dict | None) -> bool:
    if args is None:
        return False
    if ex.tool == NONE:
        return args == {}
    if ex.tool == "calculator":  # execution match: any equivalent expression counts
        try:
            want, got = safe_eval(ex.arguments["expression"]), safe_eval(args.get("expression", ""))
        except Exception:  # noqa: BLE001
            return False
        return abs(want - got) <= 1e-6 * max(1.0, abs(want))
    norm = lambda d: {k: str(v).strip().lower() for k, v in d.items()}  # noqa: E731
    return norm(ex.arguments) == norm(args)


def evaluate(tc, examples: list[ToolExample], verbose: bool = True, mode: str = "cache+spec") -> dict:
    rows, secs = [], []
    sync = (torch.mps.synchronize if tc.device.type == "mps" else
            torch.cuda.synchronize if tc.device.type == "cuda" else (lambda: None))
    for i, ex in enumerate(examples):
        sync()
        t0 = time.perf_counter()
        c = tc.call(ex.query, ex.functions + [NONE] if ex.functions else None, mode=mode)
        sync()
        secs.append(time.perf_counter() - t0)
        rows.append((ex, c))
        if verbose and (i + 1) % 25 == 0:
            acc = sum(e.tool == x.tool for e, x in rows) / len(rows)
            print(f"  {i + 1}/{len(examples)} tool_acc={acc:.3f}", flush=True)

    n = len(rows)
    tool_ok = [e.tool == c.tool for e, c in rows]
    full_ok = [t and args_correct(e, c.arguments) for t, (e, c) in zip(tool_ok, rows)]
    summary = {
        "tool_accuracy": round(sum(tool_ok) / n, 4),
        "full_call_accuracy": round(sum(full_ok) / n, 4),  # right tool and right arguments
        "valid_rate": round(sum(c.valid for _, c in rows) / n, 4),
        "tool_ece": round(ece([c.tool_confidence for _, c in rows], tool_ok), 4),
    }
    for tool in sorted({e.tool for e, _ in rows if not e.functions}):  # per built-in tool (not per BFCL function)
        idx = [i for i, (e, _) in enumerate(rows) if e.tool == tool]
        summary[f"{tool}_tool_acc"] = round(sum(tool_ok[i] for i in idx) / len(idx), 4)
        if tool != NONE:
            got_tool = [i for i in idx if tool_ok[i]]
            summary[f"{tool}_args_acc"] = round(sum(full_ok[i] for i in got_tool) / max(1, len(got_tool)), 4)
    unseen = [i for i, (e, _) in enumerate(rows)
              if e.tool == "get_weather" and e.arguments.get("location") in EVAL_ONLY_CITIES]
    if unseen:
        summary["weather_unseen_city_acc"] = round(sum(full_ok[i] for i in unseen) / len(unseen), 4)
    st = [c.stats for _, c in rows]
    summary["median_seconds"] = round(statistics.median(secs), 4)
    summary["mean_forward_calls"] = round(statistics.mean(x.get("forward_calls", 0) for x in st), 2)
    summary["mean_positions"] = round(statistics.mean(x.get("positions", 0) for x in st), 1)
    summary["drafted"] = sum(x.get("drafted", 0) for x in st)
    summary["accepted"] = sum(x.get("accepted", 0) for x in st)
    summary["n"] = n
    errors = [{"query": e.query, "gold_tool": e.tool, "gold_args": e.arguments, "pred_tool": c.tool,
               "pred_args": c.raw_arguments, "tool_conf": round(c.tool_confidence, 3), "errors": c.errors}
              for (e, c), ok in zip(rows, full_ok) if not ok]
    return {"summary": summary, "errors": errors}

