"""Shared helpers: model loading, batching, answer-position logits, training config, calibration."""

from __future__ import annotations

import argparse
import json
import os
import string
from dataclasses import dataclass, field
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import models

LETTERS = string.ascii_uppercase  # tool options are lettered A, B, C, ...


# ---- loading ------------------------------------------------------------------------------------------

def pick_device(device: str | None = None) -> torch.device:
    if device and device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync_device(device: torch.device) -> None:
    """Block until queued GPU/MPS work finishes (for accurate timing)."""
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def pick_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "mps":
        return torch.bfloat16
    return torch.float32


def load_base(model_name: str | None = None, device: str | None = None):
    """Base model by short name (see models.py), Hugging Face id or local folder."""
    dev = pick_device(device)
    model_name = models.hf_id(model_name)
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # Right padding is safe for causal attention and for the recurrent linear-attention layers.
    tok.padding_side = "right"
    if os.environ.get("TOOL_CALLER_QUANT") == "4bit" and dev.type == "cuda":
        # 27B does not fit in 2x24 GB in bf16: load it in 4-bit (bitsandbytes NF4, bf16 compute) over all visible GPUs
        from transformers import BitsAndBytesConfig

        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=q, dtype=torch.bfloat16,
                                                     device_map=os.environ.get("TOOL_CALLER_DEVICE_MAP") or "auto")
    elif os.environ.get("TOOL_CALLER_DEVICE_MAP") and dev.type == "cuda":
        # models too big for one GPU: spread the layers over all visible GPUs (e.g. TOOL_CALLER_DEVICE_MAP=auto)
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=pick_dtype(dev),
                                                     device_map=os.environ["TOOL_CALLER_DEVICE_MAP"])
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=pick_dtype(dev)).to(dev)
    return model, tok


def load_model(path: str | Path | None = None, device: str | None = None, base_model: str | None = None):
    """Load a base model (short name, id or dir), or a LoRA adapter dir (merged into its base for fast inference)."""
    path = path or models.default_base()
    p = Path(path)
    if (p / "adapter_config.json").exists():
        from peft import PeftModel

        base = base_model or json.loads((p / "adapter_config.json").read_text())["base_model_name_or_path"]
        model, tok = load_base(base, device)
        return PeftModel.from_pretrained(model, str(p)).merge_and_unload(), tok
    return load_base(str(path), device)


def check_model_path(parser: argparse.ArgumentParser, model: str) -> None:
    """Fail clearly on a missing local model dir, instead of letting it be looked up on the HF Hub (401)."""
    p = Path(model).expanduser()
    looks_local = model.startswith((".", "/", "~")) or (bool(p.parts) and p.parts[0] in ("outputs", "checkpoints", "models"))
    if looks_local and not p.exists():
        others = sorted(str(d.parent) for d in Path("outputs").glob("*/adapter_config.json")) if Path("outputs").exists() else []
        hint = f" Trained models found: {', '.join(others)} (pass one with --model)." if others else ""
        parser.error(f"model folder '{model}' does not exist. Train it first with "
                     f"`toolflash train --config configs/tools.yaml`, or pass --model "
                     f"{models.default_base()} for the untrained base model.{hint}")


# ---- tensors ------------------------------------------------------------------------------------------

def pad_batch(seqs: list[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        mask[i, : len(s)] = 1
    return ids, mask


def answer_logits(model, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Next-token logits at the last real token of each (right-padded) row: [batch, vocab].

    Runs the transformer body, then the LM head only at that position. Full logits would be
    batch x seq x ~248k vocab, which is gigabytes. Works on plain and PEFT-wrapped models.
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = base.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
    last = (attention_mask.sum(1) - 1).to(hidden.device)  # hidden may sit on another GPU (device_map)
    return base.lm_head(hidden[torch.arange(hidden.size(0), device=hidden.device), last])


def letter_token_ids(tokenizer) -> list[int]:
    """Token id of each letter A-Z (each must be a single token, true for the Qwen tokenizers)."""
    ids = []
    for c in LETTERS:
        toks = tokenizer(c, add_special_tokens=False)["input_ids"]
        if len(toks) != 1:
            raise ValueError(f"letter {c!r} is not a single token for this tokenizer")
        ids.append(toks[0])
    return ids


# ---- training config ----------------------------------------------------------------------------------

@dataclass
class TrainConfig:
    base_model: str = ""       # short name (models.py), HF id or folder; "" = models.default_base()
    train_path: str = "data/train.jsonl"
    eval_path: str = "data/eval.jsonl"
    output_dir: str = ""       # "" = outputs/<base short name>-lora-<config name>[-learned] (models.adapter_dir)
    device: str = "auto"
    seed: int = 42
    epochs: int = 2
    max_train_examples: int = 0  # 0 = all
    batch_size: int = 8
    grad_accum: int = 2
    lr: float = 2e-4
    weight_decay: float = 0.0
    warmup_ratio: float = 0.05
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_targets: list[str] = field(default_factory=list)  # empty = models.lora_targets() (registry or auto)
    max_seq_len: int = 1024    # longer training sequences are skipped
    prompt: str = "two-stage"  # "two-stage" (function list + parameter turn) or "learned" (fixed set, no list)
    eval_limit: int = 100      # held-out examples for the in-training checks (0 = all)
    log_every: int = 10        # optimizer steps between training-batch loss / KL lines
    eval_every: int = 25       # optimizer steps between held-out loss / KL checks (0 = only at epoch ends)

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides) -> "TrainConfig":
        data = yaml.safe_load(Path(path).read_text()) or {}
        data.update({k: v for k, v in overrides.items() if v is not None})
        cfg = cls(**data)
        cfg.base_model = cfg.base_model or models.default_base()
        cfg.output_dir = cfg.output_dir or models.adapter_dir(cfg.base_model, Path(path).stem, cfg.prompt)
        return cfg


# ---- metrics ------------------------------------------------------------------------------------------

def ece(confidences: list[float], correct: list[bool], bins: int = 10) -> float:
    """Expected calibration error: average gap between confidence and accuracy, over confidence bins."""
    total, err = len(confidences), 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, c in enumerate(confidences) if lo < c <= hi or (b == 0 and c == 0)]
        if idx:
            avg_c = sum(confidences[i] for i in idx) / len(idx)
            avg_a = sum(correct[i] for i in idx) / len(idx)
            err += len(idx) / total * abs(avg_c - avg_a)
    return err
