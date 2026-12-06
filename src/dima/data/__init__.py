"""Real-data dataset construction and adapters to the training batch contract."""

from math import ceil

import numpy as np
import torch

from ..surrogates import SceneEdit
from ..synthetic import TrainingBatch
from .drivelm import DriveLM
from .nuscenes import NuScenesDataset


def make_dataset(config, *, training):
    data = dict(config["data"])
    data.pop("backend")
    train_split = data.pop("train_split", "train")
    eval_split = data.pop("eval_split", "full_val")
    eval_manifest = data.pop("eval_manifest", None)
    train_scenes = data.pop("train_scenes", None)
    eval_scenes = data.pop("eval_scenes", None)
    vision = config["vision"]
    qa = DriveLM(data.pop("drivelm", None), data.pop("qa_cache", None), config["train"]["seed"])
    dataset = NuScenesDataset(
        **data, split=train_split if training else eval_split,
        manifest=None if training else eval_manifest, split_scenes=train_scenes if training else eval_scenes,
        history=vision["time_frames"], image_size=vision["image_size"], agents=vision["agents"],
        with_future_images=training and config["ablation"]["future"], require_full_future=training,
        require_future_cameras=training,
        drivelm=qa,
    )
    if not len(dataset):
        raise ValueError(f"No usable nuScenes samples in {dataset.split} under {dataset.root}")
    return dataset


def image_batch(samples, device):
    return torch.from_numpy(np.stack([item["images"] for item in samples])).to(device, torch.float32) / 255


def _edit(sample):
    """Create a stop-before-obstacle edit along the observed ego path when possible."""
    xy = sample["ego_frame_xy"]
    active = sample["agent_valid"].any(axis=-1)
    distances = np.linalg.norm(np.diff(np.vstack(([0, 0], xy)), axis=0), axis=1).cumsum()
    insert = int(np.searchsorted(distances, 8))
    if insert < len(xy) and sample["ego_valid"][insert]:
        position = xy[insert]
        # Steer along the annotated route and cap progress before the inserted car.
        stop = distances[insert] - 5
        edited = np.stack([np.interp(np.minimum(distances, stop), np.r_[0, distances],
                                     np.r_[0, coordinate]) for coordinate in xy.T], axis=-1)
        new = np.repeat(position[None], len(xy), axis=0)
        if not np.any(np.linalg.norm(sample["agents"] - new, axis=-1)[sample["agent_valid"]] < 4):
            return True, 0, new, edited, True, ("What if a stopped car appears ahead?", "Slow down and stop behind it.")
    if active.any():
        # A removal uses the observed route when the removed actor stays clear of it.
        safe = ((np.linalg.norm(sample["agents"] - xy, axis=-1) > 5) | ~sample["agent_valid"]).all(axis=-1)
        removable = np.flatnonzero(active & safe)
        if len(removable):
            return False, removable[0], np.zeros_like(xy), xy, True, (
                "What if that off-route road user is removed?", "Continue along the planned route.")
    return False, 0, np.zeros_like(xy), xy, False, ("Should the ego continue?", "Continue along the observed route.")


def collate_training(samples, config, device):
    def tensor(values, dtype=None):
        return torch.as_tensor(np.asarray(values), dtype=dtype, device=device)

    adds, indices, additions, edited, edit_valid, edit_qa = zip(*map(_edit, samples))
    batch_size = len(samples)
    future_images, future_metadata = None, None
    if "future_images" in samples[0]:
        future_images = tensor([s["future_images"] for s in samples], torch.float32) / 255
        future_metadata = tuple([s["future_metadata"][i] for s in samples] for i in range(2))
    edit = SceneEdit(tensor(adds), tensor(indices), tensor(additions, torch.float32),
                     torch.zeros(batch_size, dtype=torch.long, device=device), tensor(edited, torch.float32))
    return TrainingBatch(
        image_batch(samples, device), future_images,
        tensor([s["ego_frame_xy"] for s in samples]), tensor([s["ego_valid"] for s in samples]),
        tensor([s["agents"] for s in samples]), tensor([s["agent_valid"] for s in samples]),
        torch.zeros(batch_size, config["vision"]["map_tokens"], 2, device=device),
        [s["qa"] for s in samples], edit, list(edit_qa), [s["metadata"] for s in samples], future_metadata,
        agent_centers=tensor([s["agent_centers"] for s in samples]), edit_valid=tensor(edit_valid),
        map_valid=torch.zeros(batch_size, config["vision"]["map_tokens"], dtype=torch.bool, device=device),
    )


class DatasetBatches:
    """Epoch-seeded shuffling with equally many batches on each DDP rank."""

    def __init__(self, dataset, config, rank=0, world_size=1):
        self.dataset, self.config = dataset, config
        self.rank, self.world_size = rank, world_size
        self.epoch = None

    def steps_per_epoch(self, size):
        return ceil(len(self.dataset) / (size * self.world_size))

    def __call__(self, size, step, device):
        count = self.steps_per_epoch(size)
        epoch, offset = divmod(step, count)
        if epoch != self.epoch:
            rng = np.random.default_rng(self.config["train"]["seed"] + epoch)
            order = rng.permutation(len(self.dataset))
            self.indices = np.resize(order, count * size * self.world_size)[self.rank::self.world_size]
            self.dataset.set_epoch(epoch)
            self.epoch = epoch
        indices = self.indices[offset * size:(offset + 1) * size]
        return collate_training([self.dataset[i] for i in indices], self.config, device)
