"""Evaluate fixed synthetic or nuScenes samples with both planning protocols."""

import numpy as np
import torch

from ..data import image_batch, make_dataset
from ..synthetic import synthetic_batch
from .metrics import evaluate, trajectory_yaw

PROTOCOLS = ("standardized", "vad")


def synthetic_obstacles(batch):
    actors = batch.agents.cpu().numpy()
    sizes = np.broadcast_to([4.1, 1.8], actors.shape)
    yaw = trajectory_yaw((actors - actors[:, :, :1]).reshape(-1, actors.shape[-2], 2))
    boxes = np.concatenate((actors, sizes, yaw.reshape(*actors.shape[:-1], 1)), axis=-1)
    return boxes.transpose(0, 2, 1, 3)


def _merge_metrics(batches, protocol):
    result = {}
    for horizon in ("1s", "2s", "3s", *(("all_steps",) if protocol == "standardized" else ())):
        rows = [batch[horizon] for batch in batches]
        result[horizon] = {}
        for metric, count in (("l2_m", "l2_count"), ("collision_pct", "collision_count")):
            total = sum(row[count] for row in rows)
            result[horizon][count] = total
            result[horizon][metric] = (
                sum(row[metric] * row[count] for row in rows if row[count]) / total if total else None
            )
    result["avg"] = {}
    for metric in ("l2_m", "collision_pct"):
        values = [result[f"{sec}s"][metric] for sec in (1, 2, 3) if result[f"{sec}s"][metric] is not None]
        result["avg"][metric] = float(np.mean(values)) if values else None
    return result


def _real_inputs(samples, device):
    rows = [item["evaluation"] for item in samples]
    n = max(row["obstacles"].shape[1] for row in rows)
    boxes = np.zeros((len(rows), 6, n, 5), dtype=np.float32)
    types = np.full(boxes.shape[:-1], -1, dtype=int)
    mask = np.zeros_like(types, dtype=bool)
    for i, row in enumerate(rows):
        count = row["obstacles"].shape[1]
        boxes[i, :, :count] = row["obstacles"]
        types[i, :, :count] = row["obstacle_types"]
        mask[i, :, :count] = row["obstacle_valid"]
    return (
        image_batch(samples, device), [item["metadata"] for item in samples],
        np.stack([item["ego_frame_xy"] for item in samples]), boxes,
        {"valid": np.stack([item["ego_valid"] for item in samples]), "obstacle_valid": mask,
         "obstacle_types": types, "sequence_start": [row["sequence_start"] for row in rows],
         "target_yaw": np.stack([row["target_yaw"] for row in rows])},
    )


@torch.inference_mode()
def evaluate_visual(visual, config, *, device, max_samples=None, seed=71, dataset=None):
    visual.eval()
    if max_samples is not None and max_samples <= 0:
        raise ValueError("Evaluation sample limit must be positive")
    backend = config.get("data", {}).get("backend", "synthetic")
    metrics = {name: [] for name in PROTOCOLS}

    def evaluate_batch(images, metadata, target, boxes, extra):
        prediction = visual(images, metadata=metadata).float().cpu().numpy()
        for name in PROTOCOLS:
            metrics[name].append(evaluate(prediction, target, boxes, protocol=name, **extra))

    if backend == "synthetic":
        count = 4 if max_samples is None else max_samples
        batch = synthetic_batch(config["vision"], count, seed, device)
        evaluate_batch(batch.images, None, batch.ego.cpu().numpy(), synthetic_obstacles(batch), {
            "valid": batch.ego_valid.cpu().numpy(),
            "obstacle_valid": batch.agent_valid.cpu().numpy().transpose(0, 2, 1),
        })
    elif backend == "nuscenes":
        if dataset is None:
            dataset = make_dataset(config, training=False)
        count = len(dataset) if max_samples is None else min(len(dataset), max_samples)
        size = config["train"]["batch_size"]
        for start in range(0, count, size):
            samples = [dataset[i] for i in range(start, min(start + size, count))]
            evaluate_batch(*_real_inputs(samples, device))
    else:
        raise ValueError(f"Unknown data backend: {backend}")
    return count, {name: _merge_metrics(metrics[name], name) for name in PROTOCOLS}
