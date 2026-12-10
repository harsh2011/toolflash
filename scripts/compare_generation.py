"""Compare full JSON generation vs schema-guided generation: tokens and wall time.

Run: uv run python scripts/compare_generation.py   (needs outputs/toolcall-smoke and data/eval.jsonl)
"""
import json, random, statistics, time
import torch
from tool_caller.data import load
from tool_caller.model import (END, TOOL_ORDER, ToolCaller, answer_segments, boundary_text, build_prompt,
                                           encode, param_names, target_ids)
from tool_caller.tools import NONE, TOOLS

tc = ToolCaller.load("outputs/toolcall-smoke")
tok = tc.tok
exs = load("data/eval.jsonl")

# ---- 1. Token accounting over all 300 eval examples (from the gold answers) -------------------------------
rows = []
for e in exs:
    full = target_ids(tok, TOOL_ORDER, e.tool, e.arguments)  # letter + JSON + <|im_end|>, all generated
    segs = answer_segments(e.tool, e.arguments)
    spec = TOOLS[e.tool]["parameters"] if e.tool != NONE else {}
    gen_value = sum(len(encode(tok, t)) for k, t in segs if k == "value")
    free_values = [p for p in e.arguments if "enum" not in spec[p]]
    enum_values = [p for p in e.arguments if "enum" in spec[p]]
    gen = 1 + sum(len(encode(tok, str(e.arguments[p]))) for p in free_values) + len(free_values)  # letter + values + stop tokens
    forced = sum(len(encode(tok, t)) for k, t in segs if k == "fixed") + sum(len(encode(tok, e.arguments[p])) for p in enum_values)
    # scored decisions: tool + boundaries with >1 candidate + enum values
    names, i, first, boundaries = param_names(e.tool), 0, True, 0
    if e.tool != NONE:
        while True:
            cands = []
            for p in names[i:]:
                cands.append(p)
                if spec[p]["required"]:
                    break
            else:
                cands.append(END)
            boundaries += len(cands) > 1
            nxt = next((p for p in names[i:] if p in e.arguments), END)
            if nxt == END:
                break
            i, first = names.index(nxt) + 1, False
    rows.append({"tool": e.tool, "full": len(full), "gen": gen, "forced": forced,
                 "decisions": 1 + boundaries + len(enum_values)})

def summary(rs):
    f, g = sum(r["full"] for r in rs), sum(r["gen"] for r in rs)
    return {"n": len(rs), "full_gen_tokens/req": round(f / len(rs), 1), "schema_gen_tokens/req": round(g / len(rs), 1),
            "forced_by_code/req": round(sum(r["forced"] for r in rs) / len(rs), 1),
            "scored_decisions/req": round(sum(r["decisions"] for r in rs) / len(rs), 2),
            "reduction": f"{100 * (1 - g / f):.0f}%"}

print("TOKENS (all 300 eval examples)")
print(" all        ", summary(rows))
for t in ["calculator", "get_weather", NONE]:
    print(f" {t:11}", summary([r for r in rows if r["tool"] == t]))

# ---- 2. Wall-clock on real requests: free greedy generation vs schema-guided --------------------------------
@torch.no_grad()
def full_generate(query):
    ids = encode(tok, build_prompt(tok, query, TOOL_ORDER))
    x = torch.tensor([ids], device=tc.device)
    out = tc.model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=80, do_sample=False,
                            eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
                            temperature=None, top_p=None, top_k=None)
    return out.shape[1] - len(ids)

def sync():
    if tc.device.type == "mps": torch.mps.synchronize()

sample = random.Random(1).sample(exs, 45)
full_generate("warm up"); tc.call("warm up 1+1")
t_full, t_schema, n_full = {}, {}, {}
for e in sample:
    sync(); t0 = time.perf_counter(); n = full_generate(e.query); sync(); t_full.setdefault(e.tool, []).append(time.perf_counter() - t0)
    n_full.setdefault(e.tool, []).append(n)
    sync(); t0 = time.perf_counter(); tc.call(e.query); sync(); t_schema.setdefault(e.tool, []).append(time.perf_counter() - t0)
print("\nLATENCY (45 eval requests, median seconds, device=%s)" % tc.device)
for t in ["calculator", "get_weather", NONE]:
    print(f" {t:11} full={statistics.median(t_full[t]):.2f}s ({statistics.mean(n_full[t]):.1f} tok)  "
          f"schema={statistics.median(t_schema[t]):.2f}s  n={len(t_full[t])}")
allf = [x for v in t_full.values() for x in v]; alls = [x for v in t_schema.values() for x in v]
print(f" all         full={statistics.median(allf):.2f}s  schema={statistics.median(alls):.2f}s")
