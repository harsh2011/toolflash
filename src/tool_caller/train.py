"""LoRA fine-tuning of the two-tool caller.

Two-stage format: decision prompt (functions by name + description) -> letter; then a code-written turn with
only the chosen function's parameter JSON -> the arguments. Loss = cross-entropy over the letter, the argument
values/keys and end-of-turn; the code-written parameter turn is context, not a target.
Tool order in the prompt is reshuffled every epoch, so the letter must be read, not memorised.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from . import models
from .common import TrainConfig, load_base, pad_batch
from .models import lora_targets
from .data import ToolExample, load
from .model import TOOL_ORDER, ToolCaller, build_prompt, target_ids


def featurize(tok, ex: ToolExample, rng: random.Random, learned: bool = False) -> tuple[list[int], list[int]]:
    """(full sequence ids, positions of target tokens; the first one is the tool letter).

    Built-in examples: the three built-in tools in random order. Examples with their own functions (BFCL-style):
    those functions in random order, then `none` last, as at inference."""
    if ex.functions:
        fns = list(ex.functions)
        rng.shuffle(fns)
        tools = fns + ["none"]
        tool = next((f for f in fns if f["name"] == ex.tool), "none")
    else:
        tools = list(TOOL_ORDER)
        rng.shuffle(tools)
        tool = ex.tool
    if learned:  # fixed set, always in the same order: the prompt has no function list
        tools = list(TOOL_ORDER)
    prompt = tok(build_prompt(tok, ex.query, tools, learned=learned), add_special_tokens=False)["input_ids"]
    ans, is_target = target_ids(tok, tools, tool, ex.arguments, learned)
    return prompt + ans, [len(prompt) + i for i, t in enumerate(is_target) if t]


def answer_loss(model, ids: torch.Tensor, mask: torch.Tensor, targets_pos: list[list[int]]):
    """Mean CE over target tokens. Hidden states are computed for the full sequence, but the LM head
    (248k vocab) runs only at positions that predict targets. Also returns first-token (tool) accuracy."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = base.model(input_ids=ids, attention_mask=mask).last_hidden_state
    rows, pos, first, n = [], [], [], 0
    for b, tp in enumerate(targets_pos):
        first.append(n)
        rows += [b] * len(tp)
        pos += [t - 1 for t in tp]  # position t-1 predicts token t
        n += len(tp)
    rows_t, pos_t = torch.tensor(rows, device=ids.device), torch.tensor(pos, device=ids.device)
    logits = base.lm_head(hidden[rows_t, pos_t]).float()
    targets = ids[rows_t, pos_t + 1]
    loss = F.cross_entropy(logits, targets)
    first = torch.tensor(first, device=ids.device)
    tool_correct = (logits[first].argmax(-1) == targets[first]).sum().item()
    return loss, tool_correct


def train(cfg: TrainConfig) -> Path:
    from peft import LoraConfig, get_peft_model

    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_ex = load(cfg.train_path)
    if cfg.max_train_examples:
        train_ex = rng.sample(train_ex, min(cfg.max_train_examples, len(train_ex)))
    eval_ex = load(cfg.eval_path) if cfg.eval_path and Path(cfg.eval_path).exists() else []
    if eval_ex and cfg.eval_limit:
        eval_ex = random.Random(0).sample(eval_ex, min(cfg.eval_limit, len(eval_ex)))

    model, tok = load_base(cfg.base_model, cfg.device)
    targets = cfg.lora_targets or lora_targets(model, cfg.base_model)
    print(f"base model {models.hf_id(cfg.base_model)}, LoRA on {targets}", flush=True)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                                             target_modules=targets, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    dev = next(model.parameters()).device

    total = math.ceil(len(train_ex) / (cfg.batch_size * cfg.grad_accum)) * cfg.epochs
    warmup = max(1, int(total * cfg.warmup_ratio))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warmup if s < warmup else
                                              0.5 * (1 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total - warmup)))))
    print(f"train={len(train_ex)} eval={len(eval_ex)} device={dev} optimizer_steps={total}", flush=True)

    step, t0, history = 0, time.time(), []
    if eval_ex:
        history.append({"step": 0, **quick_eval(model, tok, eval_ex, "learned" if cfg.prompt == "learned" else "cache+spec")})
        print("eval", history[-1], flush=True)
    for epoch in range(cfg.epochs):
        learned = cfg.prompt == "learned"
        feats = [f for f in (featurize(tok, ex, rng, learned) for ex in train_ex) if len(f[0]) <= cfg.max_seq_len]
        order = sorted(range(len(feats)), key=lambda i: len(feats[i][0]) + rng.random() * 20)
        batches = [order[i : i + cfg.batch_size] for i in range(0, len(order), cfg.batch_size)]
        rng.shuffle(batches)
        model.train()
        run_loss, run_n, run_correct, run_seen = 0.0, 0, 0, 0
        for bi, idx in enumerate(batches):
            seqs = [feats[i][0] for i in idx]
            ids, mask = pad_batch(seqs, tok.pad_token_id)
            loss, correct = answer_loss(model, ids.to(dev), mask.to(dev), [feats[i][1] for i in idx])
            (loss / cfg.grad_accum).backward()
            run_loss += loss.item(); run_n += 1; run_correct += correct; run_seen += len(idx)
            if (bi + 1) % cfg.grad_accum == 0 or bi + 1 == len(batches):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                if step % cfg.log_every == 0:
                    print(f"epoch {epoch} step {step}/{total} loss {run_loss / run_n:.4f} "
                          f"tool_acc {run_correct / run_seen:.3f} lr {sched.get_last_lr()[0]:.2e} "
                          f"{time.time() - t0:.0f}s", flush=True)
                    run_loss, run_n, run_correct, run_seen = 0.0, 0, 0, 0
        if eval_ex:
            history.append({"step": step, "epoch": epoch, **quick_eval(model, tok, eval_ex, "learned" if cfg.prompt == "learned" else "cache+spec")})
            print("eval", history[-1], flush=True)

    model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "train_config.json").write_text(json.dumps(asdict(cfg), indent=2))
    (out / "history.json").write_text(json.dumps(history, indent=2))
    print(f"saved adapter to {out} ({time.time() - t0:.0f}s)", flush=True)
    return out


def quick_eval(model, tok, examples, mode: str = "cache+spec") -> dict:
    from .evaluate import evaluate

    model.eval()
    try:
        return evaluate(ToolCaller(model, tok), examples, verbose=False, mode=mode)["summary"]
    finally:
        model.train()
