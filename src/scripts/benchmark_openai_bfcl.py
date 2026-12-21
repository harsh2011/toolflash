"""Benchmark OpenAI Decisions API + OpenAI Luna (gpt-6-luna) on BFCL v3.

Modes:
  decision+luna  Two-stage (100% OpenAI): Stage 1 uses OpenAI Decisions API (POST /v1/decisions,
                 model=gpt-6-luna) with only function names and descriptions (+ none) in a single
                 pass (0 output tokens); Stage 2 sends only the chosen function's parameter JSON
                 to gpt-6-luna via /v1/chat/completions.
  full-json      One-stage: exact FULL_JSON_PROMPT + full function signatures sent to
                 OpenAI gpt-6-luna, returning {"name": ..., "arguments": {...}}.

Run:
  uv run python src/scripts/benchmark_openai_bfcl.py --quick-check
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_bfcl as bfcl  # noqa: E402

from toolflash import schema  # noqa: E402
from toolflash.model import FULL_JSON_PROMPT, PARAMS_PROMPT  # noqa: E402
from toolflash.tools import NONE  # noqa: E402

OPENAI_MODES = ["decision+luna", "full-json"]
OPENAI_API_BASE = "https://api.openai.com/v1"

STAGE2_SYSTEM_PROMPT = (
    "You are a tool-calling model. Given the user's request and the chosen tool's parameter schema, "
    "reply with one JSON object of arguments: {<parameter>: <value>, ...}. "
    "Omit optional parameters that are not requested or needed. Write nothing else."
)

DECISION_INSTRUCTIONS = (
    "Pick the single tool that fits the user's request. "
    "Choose 'none' if no tool is needed or no tool fits the request."
)


@dataclass
class _CallResult:
    tool: str = NONE
    arguments: dict[str, Any] = field(default_factory=dict)
    valid: bool = True
    errors: list[str] = field(default_factory=list)
    text: str = ""
    tool_confidence: float = 1.0
    tool_probabilities: dict[str, float] = field(default_factory=dict)
    api_calls: int = 0
    decision_seconds: float = 0.0
    params_seconds: float = 0.0
    decision_input_tokens: int = 0
    stage2_input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    total_tokens: int = 0


def load_env_key(name: str, env_path: Path = Path(".env")) -> str:
    val = os.environ.get(name, "").strip()
    if val:
        return val
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            if k.strip() == name:
                return v.strip().strip('"').strip("'")
    raise SystemExit(f"{name} not found in environment or {env_path}")


def _post_json(url: str, headers: dict[str, str], body: dict, timeout: float = 60.0, retries: int = 5) -> tuple[dict, float]:
    payload = json.dumps(body).encode("utf-8")
    req_headers = {"Content-Type": "application/json", **headers}
    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(url, data=payload, headers=req_headers, method="POST")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                dt = time.perf_counter() - t0
                return json.loads(resp.read().decode("utf-8")), dt
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", errors="replace")
            if e.code in (429, 500, 502, 503, 504) and attempt + 1 < retries:
                time.sleep(min(2.0 ** attempt, 16.0))
                last_err = RuntimeError(f"HTTP {e.code}: {raw[:300]}")
                continue
            raise RuntimeError(f"HTTP {e.code}: {raw[:400]}") from e
        except urllib.error.URLError as e:
            if isinstance(e.reason, socket.gaierror):
                raise
            if attempt + 1 < retries:
                time.sleep(min(2.0 ** attempt, 16.0))
                last_err = e
                continue
            raise
        except Exception as e:  # noqa: BLE001
            if attempt + 1 < retries:
                time.sleep(min(2.0 ** attempt, 16.0))
                last_err = e
                continue
            raise
    raise last_err or RuntimeError("request failed")


def _first_object(text: str) -> tuple[dict | None, str | None]:
    i = text.find("{")
    if i < 0:
        return None, "no JSON object"
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[i:])
        return (obj, None) if isinstance(obj, dict) else (None, "no JSON object")
    except json.JSONDecodeError as e:
        return None, f"invalid JSON: {e.msg}"


def _openai_json(
    openai_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    reasoning_effort: str,
) -> tuple[str, dict, float]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "response_format": {"type": "json_object"},
    }
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    if reasoning_effort == "none":
        body["temperature"] = 0.0
    resp, dt = _post_json(
        f"{OPENAI_API_BASE}/chat/completions",
        {"Authorization": f"Bearer {openai_key}"},
        body,
    )
    choices = resp.get("choices") or []
    text = ((choices[0].get("message") or {}).get("content") or "") if choices else ""
    return text, resp.get("usage") or {}, dt


def _unpack_openai_usage(usage: dict) -> tuple[int, int, int, int, int]:
    prompt_tok = int(usage.get("prompt_tokens") or 0)
    cached_tok = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    comp_tok = int(usage.get("completion_tokens") or 0)
    reason_tok = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
    visible_out = max(comp_tok - reason_tok, 0)
    total_tok = int(usage.get("total_tokens") or (prompt_tok + comp_tok))
    return prompt_tok, cached_tok, visible_out, reason_tok, total_tok


def run_decision_luna(
    openai_key: str,
    query: str,
    specs: list[dict],
    decision_model: str,
    openai_model: str,
    reasoning_effort: str,
) -> _CallResult:
    res = _CallResult()

    # Stage 1: OpenAI Decisions API (names + descriptions only, 0 output tokens)
    choices = [{"value": s["name"], "description": (s["description"].strip() or s["name"])} for s in specs]
    dec_body = {
        "model": decision_model,
        "input": f"Request: {query}",
        "questions": [
            {
                "type": "choice",
                "name": "tool",
                "instructions": DECISION_INSTRUCTIONS,
                "choices": choices,
            }
        ],
    }
    dec_resp, dt_dec = _post_json(
        f"{OPENAI_API_BASE}/decisions",
        {"Authorization": f"Bearer {openai_key}"},
        dec_body,
    )
    res.api_calls += 1
    res.decision_seconds = dt_dec
    usage = dec_resp.get("usage") or {}
    dec_in = int(usage.get("input_tokens") or 0)
    res.decision_input_tokens = dec_in
    res.cached_input_tokens += int((usage.get("input_tokens_details") or {}).get("cached_tokens") or 0)
    res.total_tokens += int(usage.get("total_tokens") or dec_in)

    answers = dec_resp.get("answers") or []
    ans = next((a for a in answers if a.get("name") == "tool"), answers[0] if answers else {})
    tool = ans.get("choice", NONE)
    res.tool = tool
    res.tool_confidence = float(ans.get("confidence") or 0.0)
    res.tool_probabilities = {
        p["value"]: round(float(p["probability"]), 6)
        for p in (ans.get("probabilities") or [])
        if isinstance(p, dict) and "value" in p
    }

    if tool == NONE:
        res.valid = True
        return res

    spec = next((t for t in specs if t["name"] == tool), None)
    if spec is None:
        res.errors.append(f"unknown function {tool!r}")
        res.valid = False
        return res
    if not spec["parameters"]:
        res.valid = True
        return res

    # Stage 2: OpenAI Luna (chosen function's parameter JSON only)
    user_prompt = (
        f"Request: {query}\n\n"
        + PARAMS_PROMPT.format(name=spec["name"], params=schema.params_json(spec))
    )
    text, u2, dt_p = _openai_json(openai_key, openai_model, STAGE2_SYSTEM_PROMPT, user_prompt, reasoning_effort)
    res.api_calls += 1
    res.params_seconds = dt_p
    res.text = text
    p_tok, c_tok, out_tok, r_tok, t_tok = _unpack_openai_usage(u2)
    res.stage2_input_tokens = p_tok
    res.cached_input_tokens += c_tok
    res.output_tokens = out_tok
    res.thought_tokens = r_tok
    res.total_tokens += t_tok

    obj, err = _first_object(text)
    if err:
        res.errors.append(err)
    else:
        res.arguments = obj or {}
    res.errors += [e for e in schema.validate(spec, res.arguments) if e not in res.errors]
    res.valid = not res.errors
    return res


def run_full_json(
    openai_key: str,
    query: str,
    specs: list[dict],
    openai_model: str,
    reasoning_effort: str,
) -> _CallResult:
    res = _CallResult()
    listing = "\n".join(f"- {schema.render(t)}" for t in specs)
    user_prompt = f"Tools:\n{listing}\n\nRequest: {query}"

    text, usage, dt = _openai_json(openai_key, openai_model, FULL_JSON_PROMPT, user_prompt, reasoning_effort)
    res.api_calls = 1
    res.params_seconds = dt
    res.text = text
    p_tok, c_tok, out_tok, r_tok, t_tok = _unpack_openai_usage(usage)
    res.stage2_input_tokens = p_tok
    res.cached_input_tokens = c_tok
    res.output_tokens = out_tok
    res.thought_tokens = r_tok
    res.total_tokens = t_tok

    obj, err = _first_object(text)
    if obj is not None:
        name = obj.get("name", NONE)
        names = [t["name"] for t in specs]
        if name == NONE:
            res.tool = NONE
        elif name in names:
            res.tool = name
            args = obj.get("arguments", obj.get("parameters", {}))
            if isinstance(args, dict):
                res.arguments = args
            else:
                res.errors.append("arguments are not a JSON object")
        else:
            res.errors.append(f"unknown function {name!r}")
    elif err:
        res.errors.append(err)

    res.tool_probabilities = {res.tool: 1.0}
    spec = next((t for t in specs if t["name"] == res.tool), None)
    if spec is not None and res.tool != NONE:
        res.errors += [e for e in schema.validate(spec, res.arguments) if e not in res.errors]
    res.valid = not res.errors
    return res


def eval_one(
    openai_key: str,
    example: dict,
    mode: str,
    decision_model: str,
    openai_model: str,
    reasoning_effort: str,
) -> dict:
    specs = schema.normalize_all(example["functions"] + [NONE])
    gold_tool = next(iter(example["gold"])) if example["gold"] else NONE
    t0 = time.perf_counter()
    try:
        if mode == "decision+luna":
            c = run_decision_luna(
                openai_key, example["query"], specs,
                decision_model, openai_model, reasoning_effort,
            )
        elif mode == "full-json":
            c = run_full_json(openai_key, example["query"], specs, openai_model, reasoning_effort)
        else:
            raise ValueError(f"unknown mode: {mode}")
    except Exception as ex:  # noqa: BLE001
        return {
            "id": example["id"], "category": example["category"], "mode": mode,
            "seconds": round(time.perf_counter() - t0, 4),
            "decision_seconds": 0.0, "params_seconds": 0.0,
            "tool": NONE, "gold_tool": gold_tool, "tool_ok": False, "call_ok": False,
            "valid": False, "errors": [f"{type(ex).__name__}: {ex}"],
            "arguments": {}, "text": "", "tool_confidence": 0.0,
            "api_calls": 0,
            "decision_input_tokens": 0, "stage2_input_tokens": 0, "cached_input_tokens": 0,
            "input_tokens": 0, "output_tokens": 0, "thought_tokens": 0, "total_tokens": 0,
            "failed": True,
        }
    dt = time.perf_counter() - t0
    call_ok = (c.tool == NONE) if bfcl.is_irrelevance(example["category"]) else bfcl.call_correct(c, example["gold"])
    return {
        "id": example["id"], "category": example["category"], "mode": mode,
        "seconds": round(dt, 4),
        "decision_seconds": round(c.decision_seconds, 4),
        "params_seconds": round(c.params_seconds, 4),
        "tool": c.tool, "gold_tool": gold_tool, "tool_ok": c.tool == gold_tool,
        "call_ok": call_ok, "valid": c.valid, "errors": c.errors,
        "arguments": c.arguments, "text": c.text,
        "tool_confidence": round(c.tool_confidence, 6),
        "api_calls": c.api_calls,
        "decision_input_tokens": c.decision_input_tokens,
        "stage2_input_tokens": c.stage2_input_tokens,
        "cached_input_tokens": c.cached_input_tokens,
        "input_tokens": c.decision_input_tokens + c.stage2_input_tokens,
        "output_tokens": c.output_tokens,
        "thought_tokens": c.thought_tokens,
        "total_tokens": c.total_tokens,
    }


def _pct(xs: list[dict], key: str) -> float:
    return 100.0 * sum(bool(x[key]) for x in xs) / max(len(xs), 1)


def summarize(rows: list[dict], modes: list[str]) -> None:
    n = len({x["id"] for x in rows})
    cats = [c for c in bfcl.CATEGORIES if any(x["category"] == c for x in rows)]
    print(f"\nBFCL v3 (OpenAI Decisions + Luna), {n} requests (right function / fully correct call; irrelevance: declined)")
    header = (
        f"{'mode':16}"
        + "".join(f"{c:>20}" for c in cats)
        + "  valid   overall   med(s)   dec_in  llm_in  out_tok  thk_tok  calls"
    )
    print(header)
    for m in modes:
        r = [x for x in rows if x["mode"] == m]
        if not r:
            continue
        cells = []
        for c in cats:
            xs = [x for x in r if x["category"] == c]
            cells.append(
                f"{_pct(xs, 'call_ok'):.1f}%"
                if bfcl.is_irrelevance(c)
                else f"{_pct(xs, 'tool_ok'):.1f}% / {_pct(xs, 'call_ok'):.1f}%"
            )
        valid_pct = _pct(r, "valid")
        overall_pct = _pct(r, "call_ok")
        med_s = statistics.median(x["seconds"] for x in r)
        dec_in = statistics.mean(x["decision_input_tokens"] for x in r)
        llm_in = statistics.mean(x["stage2_input_tokens"] for x in r)
        out_tok = statistics.mean(x["output_tokens"] for x in r)
        thk_tok = statistics.mean(x["thought_tokens"] for x in r)
        calls = statistics.mean(x["api_calls"] for x in r)
        print(
            f"{m:16}"
            + "".join(f"{c:>20}" for c in cells)
            + f" {valid_pct:5.1f}%   {overall_pct:6.1f}%   {med_s:6.3f}  {dec_in:7.1f} {llm_in:7.1f}  {out_tok:7.1f}  {thk_tok:7.1f}  {calls:5.2f}"
        )
        lat_parts = []
        for c in cats:
            xs = [x for x in r if x["category"] == c]
            lat_parts.append(f"{c}={statistics.median(x['seconds'] for x in xs):.2f}s")
        failed = sum(1 for x in r if x.get("failed"))
        print(f"  median latency: {', '.join(lat_parts)}" + (f" | failed={failed}" if failed else ""))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--decision-model", default="gpt-6-luna")
    ap.add_argument("--openai-model", default="gpt-6-luna")
    ap.add_argument("--reasoning-effort", default="low", choices=["none", "low", "medium", "high", "xhigh"])
    ap.add_argument("--limit", type=int, default=0, help="requests per category (0 = all)")
    ap.add_argument("--categories", nargs="+", default=bfcl.DEFAULT_CATEGORIES,
                    choices=list(bfcl.CATEGORIES) + ["all"])
    ap.add_argument("--quick-check", action="store_true")
    ap.add_argument("--modes", nargs="+", default=OPENAI_MODES, choices=OPENAI_MODES)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", help="default: outputs/bfcl/openai-luna/<quick_check|results>.json")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    openai_key = load_env_key("OPENAI_API_KEY")
    if a.quick_check:
        a.limit = a.limit or bfcl.QUICK_CHECK_PER_CATEGORY
    a.out = a.out or f"outputs/bfcl/openai-luna/{'quick_check' if a.quick_check else 'results'}.json"
    if "all" in a.categories:
        a.categories = bfcl.ALL_CATEGORIES

    exs = bfcl.load_examples(a.categories)
    if a.limit:
        exs = bfcl.sample(exs, a.limit)
    missing = [e["id"] for e in exs if e["gold"] is None and not bfcl.is_irrelevance(e["category"])]
    if missing:
        raise SystemExit(f"no gold answer for {len(missing)} requests, e.g. {missing[:3]}")

    rows = json.loads(Path(a.out).read_text()) if a.resume and Path(a.out).exists() else []
    seen = {(x["id"], x["mode"]) for x in rows if not x.get("failed")}
    rows = [x for x in rows if not x.get("failed")]
    tasks = [(e, m) for e in exs for m in a.modes if (e["id"], m) not in seen]
    print(
        f"OpenAI Luna BFCL (decisions={a.decision_model}, stage2={a.openai_model}, reasoning={a.reasoning_effort}): "
        f"{len(exs)} requests x {len(a.modes)} modes ({len(seen)} cached, {len(tasks)} to run, workers={a.workers})",
        flush=True,
    )

    if tasks:
        t_start = time.time()
        done_count = 0
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            futs = [
                pool.submit(
                    eval_one, openai_key, e, m,
                    a.decision_model, a.openai_model, a.reasoning_effort,
                )
                for e, m in tasks
            ]
            for fut in as_completed(futs):
                rows.append(fut.result())
                done_count += 1
                if done_count % 20 == 0 or done_count == len(tasks):
                    print(f"  {done_count}/{len(tasks)} calls done ({time.time() - t_start:.1f}s)", flush=True)
                    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
                    Path(a.out).write_text(json.dumps(rows, indent=1, ensure_ascii=False, default=str))

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=1, ensure_ascii=False, default=str))
    summarize(rows, a.modes)


if __name__ == "__main__":
    main()
