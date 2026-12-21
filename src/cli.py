"""CLI: `toolflash {build-data,train,eval,call}`."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from . import models

MODE_CHOICES = ["full-json", "full+spec", "multipass", "cache", "cache+spec", "json+spec", "learned"]  # matches model.MODES


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="toolflash")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build-data", help="Generate synthetic train/eval data with gold arguments")
    b.add_argument("--out-dir", default="data")
    b.add_argument("--n-train", type=int, default=4000)
    b.add_argument("--n-eval", type=int, default=300)
    b.add_argument("--seed", type=int, default=0)

    t = sub.add_parser("train", help="LoRA fine-tune")
    t.add_argument("--config", default="configs/tools.yaml",
                   help="configs/tools.yaml (your tools), configs/bfcl_s.yaml or configs/bfcl_f.yaml (BFCL small / full)")
    t.add_argument("--base-model", help=f"short name ({', '.join(models.BASE_MODELS)}), HF id or folder; "
                                        f"default: config, else $TOOL_CALLER_BASE, else {models.DEFAULT_BASE}")
    t.add_argument("--output-dir", help="default: outputs/<base short name>-lora-<config name>[-learned]")
    t.add_argument("--prompt", choices=["two-stage", "learned"],
                   help="learned: no function list in the prompt (fixed tool set; use with configs/tools.yaml)")
    t.add_argument("--epochs", type=int)
    t.add_argument("--max-train-examples", type=int)
    t.add_argument("--device")

    e = sub.add_parser("eval", help="Evaluate tool choice + arguments")
    e.add_argument("--model", help="adapter folder, base short name or HF id; default: the default base's adapter")
    e.add_argument("--data", default="data/eval.jsonl")
    e.add_argument("--limit", type=int)
    e.add_argument("--device")
    e.add_argument("--report")
    e.add_argument("--mode", choices=MODE_CHOICES, default="cache+spec")

    c = sub.add_parser("call", help="Pick a tool and generate its arguments for one request")
    c.add_argument("query")
    c.add_argument("--model", help="adapter folder, base short name or HF id; default: the default base's adapter")
    c.add_argument("--execute", action="store_true",
                   help="Run the tool (calculator locally; weather calls the Open-Meteo API)")
    c.add_argument("--tokens", action="store_true", help="Show per-token probabilities of generated values")
    c.add_argument("--mode", choices=MODE_CHOICES, default="cache+spec",
                   help="full-json | full+spec | multipass | cache | cache+spec (default) | json+spec | learned (adapter trained with prompt: learned)")
    c.add_argument("--functions", help="JSON file with a list of function schemas (OpenAI / BFCL format) to use "
                                       "instead of the built-in tools; 'none' is added automatically")
    c.add_argument("--device")

    a = p.parse_args(argv)
    if hasattr(a, "model") and a.model is None:
        a.model = models.default_adapter()

    if a.cmd == "build-data":
        from .data import generate, save

        tr, ev = generate(a.n_train, "train", a.seed), generate(a.n_eval, "eval", a.seed + 1)
        save(tr, Path(a.out_dir) / "train.jsonl")
        save(ev, Path(a.out_dir) / "eval.jsonl")
        print(json.dumps({"train": Counter(x.tool for x in tr), "eval": Counter(x.tool for x in ev)}, indent=2))

    elif a.cmd == "train":
        from .common import TrainConfig
        from .train import train

        train(TrainConfig.from_yaml(a.config, base_model=a.base_model, output_dir=a.output_dir, epochs=a.epochs,
                                    device=a.device, max_train_examples=a.max_train_examples,
                                    prompt=a.prompt))

    elif a.cmd == "eval":
        from .common import check_model_path
        from .data import load
        from .evaluate import evaluate
        from .model import ToolCaller

        check_model_path(p, a.model)
        examples = load(a.data)
        if a.limit:
            examples = random.Random(0).sample(examples, min(a.limit, len(examples)))
        report = evaluate(ToolCaller.load(a.model, a.device), examples, mode=a.mode)
        print(json.dumps(report["summary"], indent=2))
        print(f"{len(report['errors'])} errors; first few:")
        for err in report["errors"][:8]:
            print("  ", json.dumps(err, ensure_ascii=False))
        if a.report:
            Path(a.report).parent.mkdir(parents=True, exist_ok=True)
            Path(a.report).write_text(json.dumps(report, indent=2, ensure_ascii=False))

    elif a.cmd == "call":
        from .common import check_model_path
        from .model import ToolCaller

        check_model_path(p, a.model)
        tools = None
        if a.functions:
            fns = json.loads(Path(a.functions).read_text())
            tools = [f.get("function", f) for f in (fns if isinstance(fns, list) else [fns])] + ["none"]
        call = ToolCaller.load(a.model, a.device).call(a.query, tools, execute_tool=a.execute, mode=a.mode)
        d = call.to_dict(tokens=a.tokens)
        print(json.dumps(d, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
