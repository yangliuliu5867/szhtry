"""Deterministic synthetic image streams, BEAM fixtures, and planning supervision."""

from dataclasses import dataclass

import torch
from torch import Tensor

from .surrogates import SceneEdit
from .vision import BEAM


@dataclass
class TrainingBatch:
    images: Tensor  # [batch, history, cameras, 3, height, width]
    future_images: Tensor | None  # [batch, 2, history, cameras, 3, height, width]
    ego: Tensor
    ego_valid: Tensor
    agents: Tensor
    agent_valid: Tensor
    map_points: Tensor
    qa: list[tuple[str, str]]
    edit: SceneEdit
    edit_qa: list[tuple[str, str]]
    scene_metadata: object = None
    future_metadata: tuple[object, object] | None = None
    agent_centers: Tensor | None = None
    edit_valid: Tensor | None = None
    map_valid: Tensor | None = None


def synthetic_beam(config, batch=2, seed=0):
    generator = torch.Generator().manual_seed(seed)
    rows, cols = config["bev_grid"]
    width = config["width"]
    return BEAM(*(torch.randn(batch, length, width, generator=generator)
                  for length in (rows * cols, 1, config["agents"], config["map_tokens"])))


def synthetic_batch(config, batch, seed, device="cpu"):
    generator = torch.Generator().manual_seed(seed)
    history, cameras, size = (config[key] for key in ("time_frames", "cameras", "image_size"))
    horizon, count = config["waypoints"], config["agents"]
    times = torch.arange(1, horizon + 1).float() / 2
    base = torch.rand(batch, 1, cameras, 3, size, size, generator=generator)
    speed = 1.5 + torch.rand(batch, generator=generator) * 2
    direction = (torch.arange(batch) + seed) % 2 * 2 - 1
    timeline = torch.arange(history + 2).float() / (history + 1)
    color_shift = (direction * speed)[:, None] * timeline * 0.04
    stream = (base + color_shift[..., None, None, None, None]).clamp(0, 1)
    ego = torch.stack((speed[:, None] * times, direction[:, None] * times.square() / 4), dim=-1)
    future = torch.stack((stream[:, 1:history + 1], stream[:, 2:history + 2]), dim=1)

    agents = torch.randn(batch, count, 1, 2, generator=generator) * 0.5
    agents = agents + torch.stack((times * 2 + 4, torch.full_like(times, 4)), dim=-1)
    agents = agents + torch.arange(count)[None, :, None, None] * torch.tensor([0., 2.])
    # In removal examples the first actor obstructs the original route.
    add = (torch.arange(batch) + seed) % 2 == 0
    obstructing = ego + torch.tensor([0., 0.25])
    agents[~add, 0] = obstructing[~add]
    map_points = torch.stack((torch.linspace(0, 10, config["map_tokens"]),
                              torch.zeros(config["map_tokens"])), dim=-1).expand(batch, -1, -1)
    edited_ego = ego.clone()
    edited_ego[add, :, 1] -= direction[add, None] * (2 + times * 0.2)

    qa = []
    for i, (sign, adding) in enumerate(zip(direction.tolist(), add.tolist())):
        side = "left" if sign > 0 else "right"
        questions = (
            ("Is an agent on the ego route? ", "no" if adding else "yes"),
            ("Is the closest agent moving? ", "yes"),
            ("What will the ego vehicle do? ", f"turn {side}"),
            ("Which side should the ego steer toward? ", side),
        )
        qa.append(questions[(seed + i) % len(questions)])
    edit_qa = [("What if a car is added? ", "change lanes") if adding else
               ("What if the car is removed? ", "keep course") for adding in add.tolist()]
    edit = SceneEdit(
        add.to(device), torch.zeros(batch, dtype=torch.long, device=device),
        obstructing.to(device), torch.zeros(batch, dtype=torch.long, device=device),
        edited_ego.to(device),
    )
    return TrainingBatch(
        stream[:, :history].to(device), future.to(device), ego.to(device),
        torch.ones(batch, horizon, dtype=torch.bool, device=device), agents.to(device),
        torch.ones(batch, count, horizon, dtype=torch.bool, device=device),
        map_points.to(device), qa, edit, edit_qa,
    )
