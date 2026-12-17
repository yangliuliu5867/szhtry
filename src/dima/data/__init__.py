"""Real-data dataset construction and adapters to the training batch contract."""

from dataclasses import fields, replace
from functools import partial
from itertools import takewhile
from math import ceil, isfinite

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


def collate_training(samples, config, device, *, raw_images=False):
    def tensor(values, dtype=None):
        return torch.as_tensor(np.asarray(values), dtype=dtype, device=device)

    def images(key):
        value = tensor([s[key] for s in samples])
        return value if raw_images else value.float().div_(255)

    adds, indices, additions, edited, edit_valid, edit_qa = zip(*map(_edit, samples))
    batch_size = len(samples)
    future_images, future_metadata = None, None
    if "future_images" in samples[0]:
        future_images = images("future_images")
        future_metadata = tuple([s["future_metadata"][i] for s in samples] for i in range(2))
    edit = SceneEdit(tensor(adds), tensor(indices), tensor(additions, torch.float32),
                     torch.zeros(batch_size, dtype=torch.long, device=device), tensor(edited, torch.float32))
    return TrainingBatch(
        images("images"), future_images,
        tensor([s["ego_frame_xy"] for s in samples]), tensor([s["ego_valid"] for s in samples]),
        tensor([s["agents"] for s in samples]), tensor([s["agent_valid"] for s in samples]),
        torch.zeros(batch_size, config["vision"]["map_tokens"], 2, device=device),
        [s["qa"] for s in samples], edit, list(edit_qa), [s["metadata"] for s in samples], future_metadata,
        agent_centers=tensor([s["agent_centers"] for s in samples]), edit_valid=tensor(edit_valid),
        map_valid=torch.zeros(batch_size, config["vision"]["map_tokens"], dtype=torch.bool, device=device),
    )


def _map_tensors(batch, transform):
    return replace(batch, **{field.name: transform(value) if isinstance(value, torch.Tensor)
                            else _map_tensors(value, transform)
                            for field in fields(batch)
                            if isinstance(value := getattr(batch, field.name), (torch.Tensor, SceneEdit))})


class _PrefetchedBatch(TrainingBatch):
    def pin_memory(self):
        return _map_tensors(self, torch.Tensor.pin_memory)


def _collate_prefetch(samples, config):
    batch = collate_training(samples, config, "cpu", raw_images=True)
    return _PrefetchedBatch(**vars(batch))


class DatasetBatches:
    """Epoch-seeded shuffling with equally many batches on each DDP rank."""

    def __init__(self, dataset, config, rank=0, world_size=1):
        self.dataset, self.config = dataset, config
        self.rank, self.world_size = rank, world_size
        self.epoch = None
        self.num_workers = config["train"].get("num_workers", 0)
        if not isinstance(self.num_workers, int) or self.num_workers < 0:
            raise ValueError("num_workers must be a nonnegative integer")
        self.timeout = config["train"].get("dataloader_timeout_seconds", 120)
        if self.num_workers and (not isfinite(self.timeout) or self.timeout <= 0):
            raise ValueError("dataloader_timeout_seconds must be positive and finite")
        self.iterator = None
        self.next_step = None
        self.prefetch_open = []

    def close(self, *, drain=True):
        self.prefetch_open.clear()
        iterator = self.iterator
        self.iterator = None
        self.next_step = None
        if iterator is None:
            return
        if drain:
            # Stop issuing work and consume only the already queued batches.
            try:
                for _ in iterator:
                    pass
                return
            except BaseException:
                self._abort(iterator)
                raise
        self._abort(iterator)

    @staticmethod
    def _abort(iterator):
        # PyTorch exposes no public iterator close or worker join on an incomplete epoch.
        try:
            iterator._shutdown_workers()
        except RuntimeError:
            # PyTorch's worker-exit handler can interrupt shutdown before the joins.
            pass
        finally:
            for worker in iterator._workers:
                if worker.is_alive():
                    worker.kill()
                worker.join()

    def steps_per_epoch(self, size):
        return ceil(len(self.dataset) / (size * self.world_size))

    def position(self, size, step):
        return divmod(step, self.steps_per_epoch(size))

    def __call__(self, size, step, device):
        count = self.steps_per_epoch(size)
        epoch, offset = self.position(size, step)
        if (epoch, size) != self.epoch:
            rng = np.random.default_rng(self.config["train"]["seed"] + epoch)
            order = rng.permutation(len(self.dataset))
            self.indices = np.resize(order, count * size * self.world_size)[self.rank::self.world_size]
            self.dataset.set_epoch(epoch)
            self.epoch = (epoch, size)
            self.close()
        indices = self.indices.reshape(count, size)
        if not self.num_workers:
            return collate_training([self.dataset[i] for i in indices[offset]], self.config, device)

        pin = torch.device(device).type == "cuda" and self.config["train"].get("pin_memory", True)
        if self.iterator is None or self.next_step != step:
            self.close()
            generator = torch.Generator().manual_seed(self.config["train"]["seed"] + epoch)
            # Start at the consumed offset. Prefetching must never advance the saved position.
            pending = self.prefetch_open = [True]
            sampler = takewhile(lambda _: pending, indices[offset:].tolist())
            loader = torch.utils.data.DataLoader(
                self.dataset, batch_sampler=sampler, num_workers=self.num_workers,
                collate_fn=partial(_collate_prefetch, config=self.config), generator=generator,
                pin_memory=pin, multiprocessing_context="spawn", timeout=self.timeout,
            )
            self.iterator = iter(loader)
        try:
            cpu_batch = next(self.iterator)
        except Exception as exc:
            self.close(drain=False)
            raise RuntimeError(f"DataLoader failed at epoch {epoch}, batch {offset}") from exc
        if offset + 1 == count:
            self.close()
        else:
            self.next_step = step + 1
        batch = _map_tensors(cpu_batch, lambda tensor: tensor.to(device, non_blocking=pin))
        batch.images = batch.images.float().div_(255)
        if batch.future_images is not None:
            batch.future_images = batch.future_images.float().div_(255)
        return batch
