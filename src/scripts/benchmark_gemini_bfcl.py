"""Benchmark Gemini Decisions API + Gemini 4 Hydrogen on BFCL v3.

Modes:
  decision+hydrogen  Two-stage: Stage 1 uses the Gemini Decisions API (gemini-decision-2) with only
                     function names and descriptions (+ none) in a single pass (0 output tokens);
                     Stage 2 sends only the chosen function's parameter JSON to gemini-4-hydrogen.
  full-json          One-stage: exact FULL_JSON_PROMPT + full function signatures sent to
                     gemini-4-hydrogen, returning {"name": ..., "arguments": {...}}.

Run:
  uv run python src/scripts/benchmark_gemini_bfcl.py --quick-check
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Allow importing sibling benchmark_bfcl helpers when invoked directly.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_bfcl as bfcl  # noqa: E402

from toolflash import schema  # noqa: E402
from toolflash.model import FULL_JSON_PROMPT, PARAMS_PROMPT  # noqa: E402
from toolflash.tools import NONE  # noqa: E402

GEMINI_MODES = ["decision+hydrogen", "full-json"]
API_BASE = "https://generativelanguage.googleapis.com/v1beta"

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
    input_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    total_tokens: int = 0


def load_api_key(env_path: Path = Path(".env")) -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            if k.strip() == "GEMINI_API_KEY":
                return v.strip().strip('"').strip("'")
    raise SystemExit("GEMINI_API_KEY not found in environment or .env")


def _post_json(url: str, api_key: str, body: dict, timeout: float = 60.0, retries: int = 5) -> tuple[dict, float]:
    payload = json.dumps(body).encode("utf-8")
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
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


def _extract_generate_text(resp: dict) -> str:
    cands = resp.get("candidates") or []
    if not cands:
        return ""
    parts = (cands[0].get("content") or {}).get("parts") or []
    return "".join(p.get("text", "") for p in parts if not p.get("thought"))


def _generate_json(
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    thinking_level: str,
) -> tuple[str, dict, float]:
    body: dict[str, Any] = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
        },
    }
    if thinking_level:
        body["generationConfig"]["thinkingConfig"] = {"thinkingLevel": thinking_level}
    resp, dt = _post_json(f"{API_BASE}/models/{model}:generateContent", api_key, body)
    return _extract_generate_text(resp), resp.get("usageMetadata") or {}, dt


def run_decision_hydrogen(
    api_key: str,
    query: str,
    specs: list[dict],
    decision_model: str,
    hydrogen_model: str,
    thinking_level: str,
) -> _CallResult:
    res = _CallResult()

    # Stage 1: Gemini Decisions API (names + descriptions only, 0 output tokens)
    criteria = {s["name"]: (s["description"].strip() or s["name"]) for s in specs}
    dec_body = {
        "model": decision_model,
        "input": f"Request: {query}",
        "questions": {
            "tool": {
                "type": "choice",
                "instructions": DECISION_INSTRUCTIONS,
                "criteria": criteria,
            }
        },
    }
    dec_resp, dt_dec = _post_json(f"{API_BASE}/decisions", api_key, dec_body)
    res.api_calls += 1
    res.decision_seconds = dt_dec
    usage = dec_resp.get("usage") or {}
    res.input_tokens += int(usage.get("total_input_tokens") or 0)
    res.output_tokens += int(usage.get("total_output_tokens") or 0)
    res.total_tokens += int(usage.get("total_tokens") or 0)

    ans = (dec_resp.get("answers") or {}).get("tool") or {}
    tool = ans.get("choice", NONE)
    res.tool = tool
    res.tool_confidence = float(ans.get("confidence") or 0.0)
    res.tool_probabilities = {k: round(float(v), 6) for k, v in (ans.get("probabilities") or {}).items()}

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

    # Stage 2: Gemini 4 Hydrogen (chosen function's parameter JSON only)
    user_prompt = (
        f"Request: {query}\n\n"
        + PARAMS_PROMPT.format(name=spec["name"], params=schema.params_json(spec))
    )
    text, u2, dt_p = _generate_json(api_key, hydrogen_model, STAGE2_SYSTEM_PROMPT, user_prompt, thinking_level)
    res.api_calls += 1
    res.params_seconds = dt_p
    res.text = text
    res.input_tokens += int(u2.get("promptTokenCount") or 0)
    res.output_tokens += int(u2.get("candidatesTokenCount") or 0)
    res.thought_tokens += int(u2.get("thoughtsTokenCount") or 0)
    res.total_tokens += int(u2.get("totalTokenCount") or 0)

    obj, err = _first_object(text)
    if err:
        res.errors.append(err)
    else:
        res.arguments = obj or {}
    res.errors += [e for e in schema.validate(spec, res.arguments) if e not in res.errors]
    res.valid = not res.errors
    return res


def run_full_json(
    api_key: str,
    query: str,
    specs: list[dict],
    hydrogen_model: str,
    thinking_level: str,
) -> _CallResult:
    res = _CallResult()
    listing = "\n".join(f"- {schema.render(t)}" for t in specs)
    user_prompt = f"Tools:\n{listing}\n\nRequest: {query}"

    text, usage, dt = _generate_json(api_key, hydrogen_model, FULL_JSON_PROMPT, user_prompt, thinking_level)
    res.api_calls = 1
    res.params_seconds = dt
    res.text = text
    res.input_tokens = int(usage.get("promptTokenCount") or 0)
    res.output_tokens = int(usage.get("candidatesTokenCount") or 0)
    res.thought_tokens = int(usage.get("thoughtsTokenCount") or 0)
    res.total_tokens = int(usage.get("totalTokenCount") or 0)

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
    api_key: str,
    example: dict,
    mode: str,
    decision_model: str,
    hydrogen_model: str,
    thinking_level: str,
) -> dict:
    specs = schema.normalize_all(example["functions"] + [NONE])
    gold_tool = next(iter(example["gold"])) if example["gold"] else NONE
    t0 = time.perf_counter()
    try:
        if mode == "decision+hydrogen":
            c = run_decision_hydrogen(api_key, example["query"], specs, decision_model, hydrogen_model, thinking_level)
        elif mode == "full-json":
            c = run_full_json(api_key, example["query"], specs, hydrogen_model, thinking_level)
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
            "api_calls": 0, "input_tokens": 0, "output_tokens": 0, "thought_tokens": 0, "total_tokens": 0,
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
        "input_tokens": c.input_tokens, "output_tokens": c.output_tokens,
        "thought_tokens": c.thought_tokens, "total_tokens": c.total_tokens,
    }


def _pct(xs: list[dict], key: str) -> float:
    return 100.0 * sum(bool(x[key]) for x in xs) / max(len(xs), 1)


def summarize(rows: list[dict], modes: list[str]) -> None:
    n = len({x["id"] for x in rows})
    cats = [c for c in bfcl.CATEGORIES if any(x["category"] == c for x in rows)]
    print(f"\nBFCL v3 (Gemini), {n} requests (right function / fully correct call; irrelevance: declined)")
    header = (
        f"{'mode':19}"
        + "".join(f"{c:>20}" for c in cats)
        + "  valid   overall   med(s)   in_tok  out_tok  thk_tok  calls"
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
        in_tok = statistics.mean(x["input_tokens"] for x in r)
        out_tok = statistics.mean(x["output_tokens"] for x in r)
        thk_tok = statistics.mean(x["thought_tokens"] for x in r)
        calls = statistics.mean(x["api_calls"] for x in r)
        print(
            f"{m:19}"
            + "".join(f"{c:>20}" for c in cells)
            + f" {valid_pct:5.1f}%   {overall_pct:6.1f}%   {med_s:6.3f}  {in_tok:7.1f}  {out_tok:7.1f}  {thk_tok:7.1f}  {calls:5.2f}"
        )
        # Per-category latency breakdown
        lat_parts = []
        for c in cats:
            xs = [x for x in r if x["category"] == c]
            lat_parts.append(f"{c}={statistics.median(x['seconds'] for x in xs):.2f}s")
        failed = sum(1 for x in r if x.get("failed"))
        print(f"  median latency: {', '.join(lat_parts)}" + (f" | failed={failed}" if failed else ""))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--decision-model", default="gemini-decision-2")
    ap.add_argument("--hydrogen-model", default="gemini-4-hydrogen")
    ap.add_argument("--thinking-level", default="LOW", choices=["LOW", "MEDIUM", "HIGH", "XHIGH"])
    ap.add_argument("--limit", type=int, default=0, help="requests per category (0 = all)")
    ap.add_argument("--categories", nargs="+", default=bfcl.DEFAULT_CATEGORIES,
                    choices=list(bfcl.CATEGORIES) + ["all"])
    ap.add_argument("--quick-check", action="store_true",
                    help="fixed sample of 50 requests per category (100 total for default categories)")
    ap.add_argument("--modes", nargs="+", default=GEMINI_MODES, choices=GEMINI_MODES)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", help="default: outputs/bfcl/gemini/<quick_check|results>.json")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    api_key = load_api_key()
    if a.quick_check:
        a.limit = a.limit or bfcl.QUICK_CHECK_PER_CATEGORY
    a.out = a.out or f"outputs/bfcl/gemini/{'quick_check' if a.quick_check else 'results'}.json"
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
        f"Gemini BFCL: {len(exs)} requests x {len(a.modes)} modes "
        f"({len(seen)} cached, {len(tasks)} to run, workers={a.workers})",
        flush=True,
    )

    if tasks:
        t_start = time.time()
        done_count = 0
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            futs = [
                pool.submit(eval_one, api_key, e, m, a.decision_model, a.hydrogen_model, a.thinking_level)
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
