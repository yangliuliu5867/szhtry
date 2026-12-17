"""Atomic training snapshots with the format used by vision-only inference."""

import os
import random
import re
import tempfile
from pathlib import Path

import numpy as np
import torch


def save_checkpoint(path, model, config, training=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    teacher = None
    if model.teacher is not None:
        if config["teacher"]["backend"] == "llava":
            # The frozen language model is reconstructed from the configured base.
            parameters = dict(model.teacher.named_parameters())
            teacher = {key: value for key, value in model.teacher.state_dict().items()
                       if key not in parameters or parameters[key].requires_grad}
        else:
            teacher = model.teacher.state_dict()
    payload = {"format": 1, "vision_config": config["vision"], "config": config,
               "visual": model.visual.state_dict(), "teacher": teacher}
    if training is not None:
        payload["training"] = training
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _sync_directory(path.parent)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _sync_directory(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish_checkpoint(source, destination):
    """Publish a second name for the same completed snapshot."""
    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        temporary = Path(directory) / destination.name
        os.link(source, temporary)
        os.replace(temporary, destination)
    _sync_directory(destination.parent)


def prune_checkpoints(output, keep, current):
    """Retain the current snapshot and the newest numbered snapshots for this output."""
    if keep is None:
        return
    pattern = re.compile(
        rf"{re.escape(output.stem)}\.phase[12]\.update[0-9]{{8,}}{re.escape(output.suffix)}"
    )
    older = [path for path in output.parent.iterdir()
             if path != current and pattern.fullmatch(path.name) and path.is_file()]
    older.sort(key=lambda path: (path.stat().st_mtime_ns, path.name), reverse=True)
    for path in older[keep - 1:]:
        path.unlink(missing_ok=True)
    if len(older) >= keep:
        _sync_directory(output.parent)


def restore_model(model, checkpoint, config):
    model.visual.load_state_dict(checkpoint["visual"])
    if model.teacher is None:
        return
    teacher = checkpoint["teacher"]
    if config["teacher"]["backend"] != "llava":
        model.teacher.load_state_dict(teacher)
        return
    all_parameters = dict(model.teacher.named_parameters())
    expected = {key for key in model.teacher.state_dict()
                if key not in all_parameters or all_parameters[key].requires_grad}
    if set(teacher) != expected:
        raise ValueError("Checkpoint teacher tensors do not match the configured trainable state")
    model.teacher.load_state_dict(teacher, strict=False)


def capture_rng(device):
    # Store only primitive values and tensors so weights_only loading remains possible.
    algorithm, keys, position, has_gauss, cached_gauss = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (algorithm, keys.tolist(), position, has_gauss, cached_gauss),
        "torch": torch.random.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state, device):
    random.setstate(state["python"])
    algorithm, keys, position, has_gauss, cached_gauss = state["numpy"]
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached_gauss))
    torch.random.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)
