"""Run the six cumulative DiMA experiments and compare their planning metrics."""

import argparse
import json
import os
from pathlib import Path

import torch

from .config import ABLATIONS, DEFAULT_CONFIG, load_config
from .data import make_dataset
from .eval.dataset import PROTOCOLS, evaluate_visual
from .train import configure_runtime, make_batches, train_two_stages

LABELS = ("Baseline", "+BEAM+VQA", "+KL", "+Recon", "+Future", "+SceneEdit (Full DiMA)")


def write_reports(report, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "ablation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    rows = [
        "# DiMA cumulative ablation",
        "",
        f"Data **{report['backend']} / {report['split']}**, {report['sample_count']} evaluation samples per run.",
        "",
        "| Ablation | Protocol | L2 1s (m) | L2 2s (m) | L2 3s (m) | L2 avg (m) | "
        "Collision 1s (%) | Collision 2s (%) | Collision 3s (%) | Collision avg (%) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for experiment in report["experiments"]:
        for protocol in PROTOCOLS:
            metrics = experiment["metrics"][protocol]
            values = [metrics[h][key] for key in ("l2_m", "collision_pct") for h in ("1s", "2s", "3s", "avg")]
            cells = [experiment["label"], "VAD" if protocol == "vad" else protocol]
            cells.extend("—" if value is None else f"{value:.4f}" for value in values)
            rows.append("| " + " | ".join(cells) + " |")
    (output / "ablation.md").write_text("\n".join(rows) + "\n")


def run_ablation(config_path, output, *, smoke=False, max_samples=None, phase1_checkpoint=None,
                 phase1_steps=None, phase2_steps=None, qlora=False, trust_vad_checkpoint=False, log=print):
    output = Path(output)
    experiments = []
    evaluation_dataset = None
    for name, label in zip(ABLATIONS, LABELS):
        config = load_config(config_path, name)
        train = config["train"]
        backend = config.get("data", {}).get("backend", "synthetic")
        if smoke:
            if backend != "synthetic" or config["vision"].get("encoder_factory"):
                raise ValueError("--smoke requires a synthetic local configuration")
            train.update(device="cpu", phase1_steps=1, phase2_steps=2, scheduler="cosine",
                         gradient_accumulation_steps=2)
        if phase1_checkpoint is not None:
            train["phase1_checkpoint"] = str(phase1_checkpoint)
        if trust_vad_checkpoint:
            train["trust_vad_checkpoint"] = True
        if phase1_steps is not None:
            train["phase1_steps"] = phase1_steps
        if phase2_steps is not None:
            train["phase2_steps"] = phase2_steps
        if qlora:
            config["teacher"].setdefault("qlora", {})["enabled"] = True
        configure_runtime(config)
        if backend == "nuscenes" and evaluation_dataset is None:
            evaluation_dataset = make_dataset(config, training=False)
        save_path = output / f"{name}.pt"
        log(label)
        model = train_two_stages(config, make_batches(config), save_path, log=log)
        count, metrics = evaluate_visual(model.visual, config, device=train["device"],
                                         max_samples=max_samples, dataset=evaluation_dataset)
        experiments.append({"id": name, "label": label, "tasks": config["ablation"], "metrics": metrics,
                            "checkpoint": save_path.name})
        del model
        if torch.device(train["device"]).type == "cuda":
            torch.cuda.empty_cache()
    split = config.get("data", {}).get("eval_split", "synthetic")
    report = {"backend": backend, "split": split, "sample_count": count,
              "evaluation_seed": 71 if backend == "synthetic" else None, "experiments": experiments}
    write_reports(report, output)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=Path("runs/ablation"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--phase1-checkpoint", type=Path)
    parser.add_argument("--phase1-steps", type=int)
    parser.add_argument("--phase2-steps", type=int)
    parser.add_argument("--qlora", action="store_true")
    parser.add_argument("--trust-vad-checkpoint", action="store_true")
    args = parser.parse_args(argv)
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        parser.error("Run ablations from one process. Use torchrun with dima.train for multi-GPU training.")
    run_ablation(args.config, args.output, smoke=args.smoke, max_samples=args.max_samples,
                 phase1_checkpoint=args.phase1_checkpoint, phase1_steps=args.phase1_steps,
                 phase2_steps=args.phase2_steps, qlora=args.qlora, trust_vad_checkpoint=args.trust_vad_checkpoint)
    print(f"reports={args.output / 'ablation.md'},{args.output / 'ablation.json'}")


if __name__ == "__main__":
    main()
