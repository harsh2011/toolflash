"""Base-model selection: one place that knows which models can be used and how.

Everything that needs a base model (training, evaluation, the BFCL benchmark, the tests) takes a name from
here, a Hugging Face id, or a local folder. Adding a model = adding one entry to BASE_MODELS.

Choose the model:
    TOOL_CALLER_BASE=qwen3.5-0.8b uv run pytest -q               # tests (default: DEFAULT_BASE)
    uv run python src/scripts/benchmark_bfcl.py --model qwen3-0.6b    # benchmark
    uv run toolflash train --config configs/tools.yaml --base-model qwen3-0.6b

Requirements for a new model: a chat template with `enable_thinking` (or none needed), letters A-Z as single
tokens, and an end-of-turn token as `eos_token`. LoRA targets default to every linear layer except the LM head.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class BaseModel:
    name: str                   # short name used in configs and output folders
    hf_id: str                  # Hugging Face id
    notes: str = ""
    lora_targets: tuple[str, ...] = field(default=())  # empty = every linear layer except lm_head


BASE_MODELS: dict[str, BaseModel] = {m.name: m for m in [
    BaseModel("qwen3-0.6b", "Qwen/Qwen3-0.6B",
              "0.6B, 28 standard attention layers. Default: smallest, fast on Mac (no fallback kernels)."),
    BaseModel("qwen3.5-0.8b", "Qwen/Qwen3.5-0.8B",
              "0.8B, 18 Gated DeltaNet + 6 full-attention layers. Slow PyTorch fallback kernels on Mac.",
              ("q_proj", "k_proj", "v_proj", "o_proj",       # full-attention layers
               "in_proj_qkv", "in_proj_z", "out_proj",       # Gated DeltaNet (linear-attention) layers
               "gate_proj", "up_proj", "down_proj")),        # MLP
]}
_T = BASE_MODELS["qwen3.5-0.8b"].lora_targets
for _n, _p, _note in [("2b", "2B", "2B"), ("4b", "4B", "4B"), ("9b", "9B", "9B"), ("27b", "27B", "27B")]:
    BASE_MODELS[f"qwen3.5-{_n}"] = BaseModel(f"qwen3.5-{_n}", f"Qwen/Qwen3.5-{_p}",
                                           f"{_note}, same architecture as qwen3.5-0.8b (Gated DeltaNet + full attention).", _T)
DEFAULT_BASE = "qwen3.5-4b"


def default_base() -> str:
    """The base model in use: $TOOL_CALLER_BASE, else DEFAULT_BASE."""
    return os.environ.get("TOOL_CALLER_BASE", DEFAULT_BASE)


def hf_id(name: str | None = None) -> str:
    """Short name, Hugging Face id or local folder -> what `from_pretrained` takes."""
    name = name or default_base()
    return BASE_MODELS[name].hf_id if name in BASE_MODELS else name


def short_name(name: str | None = None) -> str:
    """Short name for output folders: registry name, or a slug of the id / folder."""
    name = name or default_base()
    for m in BASE_MODELS.values():
        if name in (m.name, m.hf_id):
            return m.name
    return re.sub(r"[^a-z0-9._]+", "-", Path(name).name.lower()).strip("-")


def adapter_dir(name: str | None = None, config: str = "tools", prompt: str = "two-stage") -> str:
    """Where a LoRA adapter is written: outputs/<base short name>-lora-<config name>, plus -learned for the learned
    prompt (configs/tools.yaml -> outputs/qwen3.5-0.8b-lora-tools)."""
    return f"outputs/{short_name(name)}-lora-{config}" + ("-learned" if prompt == "learned" else "")


def default_adapter(name: str | None = None) -> str:
    """The adapter used when none is given: the one trained on the tools data (configs/tools.yaml)."""
    return adapter_dir(name)


def lora_targets(model, name: str | None = None) -> list[str]:
    """LoRA target module names: the registry's list, else every distinct linear layer name except the head."""
    import torch.nn as nn

    entry = BASE_MODELS.get(short_name(name))
    if entry and entry.lora_targets:
        return list(entry.lora_targets)
    names = {n.rsplit(".", 1)[-1] for n, m in model.named_modules() if isinstance(m, nn.Linear)}
    return sorted(names - {"lm_head"})
