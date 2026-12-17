"""Two-stage training and joint checkpoint serialization."""

import argparse
import json
import os
import random
import time
from contextlib import nullcontext
from copy import deepcopy
from math import ceil
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from .checkpoint import (
    capture_rng, prune_checkpoints, publish_checkpoint, restore_model, restore_rng, save_checkpoint,
)
from .config import ABLATIONS, DEFAULT_CONFIG, load_config
from .data import DatasetBatches, make_dataset
from .model import DiMA
from .synthetic import synthetic_batch
from .vision import VisualPlanner


def _steps(train, stage, batches):
    steps = train.get(f"phase{stage}_steps")
    if steps is None:
        if not hasattr(batches, "steps_per_epoch"):
            raise ValueError(f"phase{stage}_epochs requires a dataset with a defined epoch length")
        steps = train[f"phase{stage}_epochs"] * batches.steps_per_epoch(train["batch_size"])
    if not isinstance(steps, int) or steps < 0:
        raise ValueError(f"phase{stage}_steps must resolve to a nonnegative integer")
    return steps


def train_stage(stage, model, train, batches, device, steps, *, start=0, distributed=False,
                log=print, resume=None, snapshot=None, deadline=None):
    if steps == 0:
        return False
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
    first, updates = 0, 0
    size = train["batch_size"]
    position = getattr(batches, "position", lambda size, step: (0, step))
    steps_per_epoch = getattr(batches, "steps_per_epoch", lambda size: None)(size)
    world_size = dist.get_world_size() if distributed else 1
    if resume is not None:
        first, updates = resume["step"], resume["update_count"]
        if (resume["phase_steps"] != steps or resume["world_size"] != world_size
                or resume["steps_per_epoch"] != steps_per_epoch or not 0 <= first <= steps
                or (first % accum and first != steps)
                or resume["global_step"] != start + first
                or (resume["epoch"], resume["sampler_offset"]) != position(size, start + first)):
            raise ValueError("Checkpoint training schedule, world size or sampler position does not match")
        optimizer.load_state_dict(resume["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(resume["lr_scheduler"])
        if scaler.is_enabled():
            scaler.load_state_dict(resume["grad_scaler"])
        restore_rng(resume["rng"][dist.get_rank() if distributed else 0], device)
        log(json.dumps({"resumed_phase": stage, "step": first, "global_step": start + first,
                        "update_count": updates, "lr": optimizer.param_groups[0]["lr"]}))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    optimizer.zero_grad(set_to_none=True)
    stopped = False
    for step in range(first, steps):
        batch = batches(size, start + step, device)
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
        advanced = False
        if update:
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            advanced = scaler.get_scale() >= scale
            if advanced:
                updates += 1
                if scheduler is not None:
                    scheduler.step()
            optimizer.zero_grad(set_to_none=True)
        log(json.dumps({"phase": stage, "step": step + 1, "global_step": start + step + 1,
                        "lr": used_lr, "optimizer_update": advanced, "update_count": updates,
                        **{name: round(loss.detach().item(), 6) for name, loss in losses.items()}}))
        if update:
            if deadline is not None:
                expired = time.monotonic() >= deadline
                if distributed:
                    flag = torch.tensor(expired, device=device)
                    dist.broadcast(flag, src=0)
                    expired = flag.item()
                stopped = expired and step + 1 < steps
            every = train.get("save_every_updates", 0)
            periodic = bool(advanced and every and updates % every == 0)
            final = stage == 2 and (step + 1 == steps or stopped)
            if snapshot is not None and (periodic or final or stopped):
                epoch, offset = position(size, start + step + 1)
                rng = capture_rng(device)
                if distributed:
                    rank_states = [None] * world_size if dist.get_rank() == 0 else None
                    dist.gather_object(rng, rank_states, dst=0)
                else:
                    rank_states = [rng]
                if rank_states is not None:
                    snapshot({
                        "phase": stage, "step": step + 1, "phase_steps": steps,
                        "global_step": start + step + 1, "update_count": updates,
                        "epoch": epoch, "sampler_offset": offset, "steps_per_epoch": steps_per_epoch,
                        "world_size": world_size, "rng": rank_states, "optimizer": optimizer.state_dict(),
                        "lr_scheduler": scheduler.state_dict() if scheduler is not None else None,
                        "grad_scaler": scaler.state_dict() if scaler.is_enabled() else None,
                    }, periodic, final)
            if stopped:
                break
    if device.type == "cuda":
        peak = torch.tensor(torch.cuda.max_memory_allocated(device), device=device)
        if distributed:
            dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        log(json.dumps({"phase": stage, "peak_cuda_gib": round(peak.item() / 2**30, 3)}))
    return stopped


def train_two_stages(config, batch_factory, output, *, log=print, resume=None, max_hours=None):
    """Train with a callable accepting (batch size, step index, device)."""
    train = config["train"]
    distributed = dist.is_initialized()
    primary = not distributed or dist.get_rank() == 0
    device = torch.device(train["device"])
    output = Path(output)
    latest = output.with_name(f"{output.stem}.latest{output.suffix}")
    every = train.get("save_every_updates", 0)
    if not isinstance(every, int) or every < 0:
        raise ValueError("save_every_updates must be a nonnegative integer")
    keep = train.get("keep_last_checkpoints")
    if keep is not None and (type(keep) is not int or keep < 1):
        raise ValueError("keep_last_checkpoints must be a positive integer")
    deadline = time.monotonic() + max_hours * 3600 if max_hours is not None else None
    checkpoint = state = None
    if resume is not None:
        checkpoint = torch.load(latest if resume == "latest" else resume, weights_only=True,
                                map_location="cpu", mmap=True)
        state = checkpoint.get("training")
        if checkpoint["format"] != 1 or state is None or state["phase"] not in (1, 2):
            raise ValueError("Resume requires an optimizer-boundary training checkpoint")
        runtime_keys = {"device", "save_every_updates", "num_workers", "pin_memory", "cpu_threads",
                        "dataloader_timeout_seconds", "keep_last_checkpoints"}

        def comparable(config):
            return {**config, "train": {key: value for key, value in config["train"].items()
                                        if key not in runtime_keys}}

        if comparable(checkpoint["config"]) != comparable(config):
            raise ValueError("Checkpoint configuration does not match training configuration")

    def snapshot_for(model):
        def snapshot(state, periodic, final):
            if periodic:
                path = output.with_name(
                    f"{output.stem}.phase{state['phase']}.update{state['update_count']:08d}{output.suffix}"
                )
            else:
                path = output if final else latest
            save_checkpoint(path, model, config, state)
            if final and path != output:
                publish_checkpoint(path, output)
            if path != latest:
                publish_checkpoint(path, latest)
            if periodic:
                prune_checkpoints(output, keep, path)
            log(f"checkpoint={path} device={device}")
        return snapshot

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
    phase1 = 0 if source else _steps(train, 1, batch_factory)
    resume_phase = state["phase"] if state is not None else None
    if source and resume_phase is None:
        from .adapters.vad import load_vad_checkpoint

        report = load_vad_checkpoint(
            visual, source, minimum_coverage=train.get("vad_minimum_coverage", 0.95),
            trusted=train.get("trust_vad_checkpoint", False),
        )
        if primary:
            report_path = output.with_suffix(".vad-load.json")
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(report.as_dict(), indent=2) + "\n")
            log(f"Loaded {len(report.loaded)} VAD tensors. Mapping report={report_path}")
    elif not source and resume_phase != 2:
        baseline = deepcopy(config)
        baseline["ablation"] = dict.fromkeys(config["ablation"], False)
        model = DiMA(baseline, visual)
        if resume_phase == 1:
            restore_model(model, checkpoint, config)
        stopped = train_stage(1, model, train, batch_factory, device, phase1,
                              distributed=distributed, log=log, resume=state,
                              snapshot=snapshot_for(model), deadline=deadline)
        if stopped:
            if distributed:
                dist.barrier()
            return model
    # Rank-specific choices such as reconstruction masks should differ after shared initialization.
    model = DiMA(config, visual).to(device)
    if distributed:
        torch.manual_seed(train["seed"] + dist.get_rank())
        np.random.seed(train["seed"] + dist.get_rank())
        random.seed(train["seed"] + dist.get_rank())
    phase2 = _steps(train, 2, batch_factory)
    if resume_phase == 2:
        restore_model(model, checkpoint, config)
    train_stage(2, model, train, batch_factory, device, phase2, start=phase1,
                distributed=distributed, log=log, resume=state if resume_phase == 2 else None,
                snapshot=snapshot_for(model), deadline=deadline)
    if primary:
        if resume_phase == 2 and state["step"] == phase2:
            snapshot_for(model)(state, False, True)
        elif phase2 == 0:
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
    parser.add_argument("--save-every-updates", type=int, help="Save after every N optimizer updates")
    parser.add_argument("--resume", help="Resume from a training checkpoint path or 'latest'")
    parser.add_argument("--max-hours", type=float, help="Stop and save at the first update boundary after this time")
    parser.add_argument("--qlora", action="store_true")
    parser.add_argument("--trust-vad-checkpoint", action="store_true",
                        help="Allow pickle metadata in a checkpoint from a trusted source")
    args = parser.parse_args(argv)
    config = load_config(args.config, args.ablation)
    if args.device:
        config["train"]["device"] = args.device
    if args.phase1_checkpoint:
        config["train"]["phase1_checkpoint"] = str(args.phase1_checkpoint)
    if args.max_hours is not None and not 0 < args.max_hours < float("inf"):
        parser.error("--max-hours must be positive and finite")
    for key in ("phase1_steps", "phase2_steps", "save_every_updates"):
        if getattr(args, key) is not None:
            config["train"][key] = getattr(args, key)
    if args.qlora:
        config["teacher"].setdefault("qlora", {})["enabled"] = True
    if args.trust_vad_checkpoint:
        config["train"]["trust_vad_checkpoint"] = True
    initialized = configure_runtime(config)
    batches = None
    try:
        batches = make_batches(config)
        train_two_stages(config, batches, args.output, resume=args.resume, max_hours=args.max_hours)
    except BaseException:
        if isinstance(batches, DatasetBatches):
            batches.close(drain=False)
        raise
    else:
        if isinstance(batches, DatasetBatches):
            batches.close()
    finally:
        if initialized:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
