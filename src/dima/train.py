"""Two-stage training and joint checkpoint serialization."""

import argparse
import json
import tempfile
from copy import deepcopy
from pathlib import Path

import torch

from .config import ABLATIONS, DEFAULT_CONFIG, load_config
from .model import DiMA
from .synthetic import synthetic_batch
from .vision import VisualPlanner


def save_checkpoint(path, model, config):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    teacher = None
    if model.teacher is not None:
        if config["teacher"]["backend"] == "llava":
            teacher = {key: value.detach().cpu() for key, value in model.teacher.named_parameters()
                       if value.requires_grad}
        else:
            teacher = model.teacher.state_dict()
    payload = {"format": 1, "vision_config": config["vision"], "config": config,
               "visual": model.visual.state_dict(), "teacher": teacher}
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def train_two_stages(config, batch_factory, output, *, log=print):
    """Train with a callable accepting (batch size, step index, device)."""
    train = config["train"]
    device = torch.device(train["device"])
    torch.manual_seed(train["seed"])
    visual = VisualPlanner(config["vision"]).to(device)
    baseline = deepcopy(config)
    baseline["ablation"] = dict.fromkeys(config["ablation"], False)

    def run(stage, model, start):
        model.train()
        optimizer = torch.optim.AdamW(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=train[f"phase{stage}_lr"], weight_decay=train["weight_decay"],
        )
        steps = train[f"phase{stage}_steps"]
        schedule = train["scheduler"]
        if schedule not in {"constant", "cosine"}:
            raise ValueError(f"Unknown schedule: {schedule}")
        scheduler = None
        if schedule == "cosine" and steps > 0:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
        for step in range(steps):
            batch = batch_factory(train["batch_size"], start + step, device)
            optimizer.zero_grad(set_to_none=True)
            losses = model(batch, joint=stage == 2)
            if not torch.isfinite(losses["total"]).item():
                raise FloatingPointError(f"Non-finite loss in phase {stage}, step {step + 1}")
            losses["total"].backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            log(json.dumps({"phase": stage, "step": step + 1, **{
                name: round(loss.detach().item(), 6) for name, loss in losses.items()
            }}))

    run(1, DiMA(baseline, visual), 0)
    model = DiMA(config, visual).to(device)
    run(2, model, train["phase1_steps"])
    save_checkpoint(output, model, config)
    log(f"checkpoint={output} device={device}")
    return model


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run both DiMA phases on synthetic streams")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--ablation", choices=ABLATIONS)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--output", type=Path, default=Path("runs/dima_joint.pt"))
    args = parser.parse_args(argv)
    config = load_config(args.config, args.ablation)
    if args.device:
        config["train"]["device"] = args.device
    if config["train"]["device"] == "cpu":
        torch.set_num_threads(1)

    def batches(size, step, device):
        return synthetic_batch(config["vision"], size, config["train"]["seed"] + step, device)

    train_two_stages(config, batches, args.output)


if __name__ == "__main__":
    main()
