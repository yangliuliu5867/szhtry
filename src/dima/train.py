"""Two-stage training and joint checkpoint serialization."""

import argparse
import json
import os
import random
import tempfile
from contextlib import nullcontext
from copy import deepcopy
from math import ceil
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from .config import ABLATIONS, DEFAULT_CONFIG, load_config
from .data import DatasetBatches, make_dataset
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


def _steps(train, stage, batches):
    steps = train.get(f"phase{stage}_steps")
    if steps is None:
        if not hasattr(batches, "steps_per_epoch"):
            raise ValueError(f"phase{stage}_epochs requires a dataset with a defined epoch length")
        steps = train[f"phase{stage}_epochs"] * batches.steps_per_epoch(train["batch_size"])
    if not isinstance(steps, int) or steps < 0:
        raise ValueError(f"phase{stage}_steps must resolve to a nonnegative integer")
    return steps


def train_stage(stage, model, train, batches, device, steps, *, start=0, distributed=False, log=print):
    if steps == 0:
        return
    accum = train.get("gradient_accumulation_steps", 1)
    if not isinstance(accum, int) or accum < 1:
        raise ValueError("gradient_accumulation_steps must be a positive integer")
    schedule = train.get("scheduler", "cosine")
    if schedule not in {"constant", "cosine"}:
        raise ValueError(f"Unknown schedule: {schedule}")
    precision = train.get("precision", "fp32")
    if precision not in {"fp32", "bf16", "fp16"}:
        raise ValueError(f"Unknown precision: {precision}")
    if precision == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("CUDA BF16 is unavailable on this device")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)
    model.train()
    if distributed:
        model = DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None,
                                        find_unused_parameters=True)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=train[f"phase{stage}_lr"], weight_decay=train["weight_decay"],
    )
    scheduler = None
    if schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=ceil(steps / accum), eta_min=train.get("min_lr", 0.0),
        )
    scaler = torch.amp.GradScaler(device.type, init_scale=train.get("fp16_initial_scale", 4096),
                                  enabled=precision == "fp16" and device.type in {"cuda", "cpu"})
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    optimizer.zero_grad(set_to_none=True)
    for step in range(steps):
        batch = batches(train["batch_size"], start + step, device)
        window = min(accum, steps - step // accum * accum)
        update = (step + 1) % accum == 0 or (step + 1) == steps
        sync = model.no_sync() if distributed and not update else nullcontext()
        used_lr = optimizer.param_groups[0]["lr"]
        with sync:
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                losses = model(batch, joint=stage == 2)
            finite = torch.isfinite(losses["total"]).to(torch.int32)
            if distributed:
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not finite.item():
                raise FloatingPointError(f"Non-finite loss in phase {stage}, step {step + 1}")
            scaler.scale(losses["total"] / window).backward()
        if update:
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None and scaler.get_scale() >= scale:
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)
        log(json.dumps({"phase": stage, "step": step + 1, "lr": used_lr, "optimizer_update": update,
                        **{name: round(loss.detach().item(), 6) for name, loss in losses.items()}}))
    if device.type == "cuda":
        peak = torch.tensor(torch.cuda.max_memory_allocated(device), device=device)
        if distributed:
            dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        log(json.dumps({"phase": stage, "peak_cuda_gib": round(peak.item() / 2**30, 3)}))


def train_two_stages(config, batch_factory, output, *, log=print):
    """Train with a callable accepting (batch size, step index, device)."""
    train = config["train"]
    distributed = dist.is_initialized()
    primary = not distributed or dist.get_rank() == 0
    device = torch.device(train["device"])
    torch.manual_seed(train["seed"])
    np.random.seed(train["seed"])
    random.seed(train["seed"])
    if device.type == "cuda" and train.get("allow_tf32", False):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if not primary:
        log = lambda _: None
    visual = VisualPlanner({
        **config["vision"], "gradient_checkpointing": train.get("gradient_checkpointing", False),
    }).to(device)
    source = train.get("phase1_checkpoint")
    phase1 = 0
    if source:
        from .adapters.vad import load_vad_checkpoint

        report = load_vad_checkpoint(
            visual, source, minimum_coverage=train.get("vad_minimum_coverage", 0.95),
            trusted=train.get("trust_vad_checkpoint", False),
        )
        if primary:
            report_path = Path(output).with_suffix(".vad-load.json")
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(report.as_dict(), indent=2) + "\n")
            log(f"Loaded {len(report.loaded)} VAD tensors. Mapping report={report_path}")
    else:
        phase1 = _steps(train, 1, batch_factory)
        baseline = deepcopy(config)
        baseline["ablation"] = dict.fromkeys(config["ablation"], False)
        train_stage(1, DiMA(baseline, visual), train, batch_factory, device, phase1,
                    distributed=distributed, log=log)
    # Rank-specific choices such as reconstruction masks should differ after shared initialization.
    model = DiMA(config, visual).to(device)
    if distributed:
        torch.manual_seed(train["seed"] + dist.get_rank())
        np.random.seed(train["seed"] + dist.get_rank())
        random.seed(train["seed"] + dist.get_rank())
    train_stage(2, model, train, batch_factory, device, _steps(train, 2, batch_factory), start=phase1,
                distributed=distributed, log=log)
    if primary:
        save_checkpoint(output, model, config)
        log(f"checkpoint={output} device={device}")
    if distributed:
        dist.barrier()
    return model


def make_batches(config):
    backend = config.get("data", {}).get("backend", "synthetic")
    if backend == "nuscenes":
        return DatasetBatches(make_dataset(config, training=True), config,
                              dist.get_rank() if dist.is_initialized() else 0,
                              dist.get_world_size() if dist.is_initialized() else 1)
    if backend != "synthetic":
        raise ValueError(f"Unknown data backend: {backend}")

    def batches(size, step, device):
        rank = dist.get_rank() if dist.is_initialized() else 0
        world = dist.get_world_size() if dist.is_initialized() else 1
        return synthetic_batch(config["vision"], size, config["train"]["seed"] + step * world + rank, device)
    return batches


def configure_runtime(config):
    train = config["train"]
    device = torch.device(train["device"])
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if device.type == "cuda":
        torch.cuda.set_device(local_rank if "LOCAL_RANK" in os.environ else device.index or 0)
        train["device"] = str(torch.device("cuda", torch.cuda.current_device()))
    if device.type == "cpu":
        torch.set_num_threads(train.get("cpu_threads", 1))
    if int(os.environ.get("WORLD_SIZE", 1)) > 1 and not dist.is_initialized():
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
        return True
    return False


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train DiMA on the configured data backend")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--ablation", choices=ABLATIONS)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--output", type=Path, default=Path("runs/dima_joint.pt"))
    parser.add_argument("--phase1-checkpoint", type=Path)
    parser.add_argument("--phase1-steps", type=int)
    parser.add_argument("--phase2-steps", type=int)
    parser.add_argument("--qlora", action="store_true")
    parser.add_argument("--trust-vad-checkpoint", action="store_true",
                        help="Allow pickle metadata in a checkpoint from a trusted source")
    args = parser.parse_args(argv)
    config = load_config(args.config, args.ablation)
    if args.device:
        config["train"]["device"] = args.device
    if args.phase1_checkpoint:
        config["train"]["phase1_checkpoint"] = str(args.phase1_checkpoint)
    for key in ("phase1_steps", "phase2_steps"):
        if getattr(args, key) is not None:
            config["train"][key] = getattr(args, key)
    if args.qlora:
        config["teacher"].setdefault("qlora", {})["enabled"] = True
    if args.trust_vad_checkpoint:
        config["train"]["trust_vad_checkpoint"] = True
    initialized = configure_runtime(config)
    try:
        train_two_stages(config, make_batches(config), args.output)
    finally:
        if initialized:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
