"""BEV tasks and structured agent token edits."""

from dataclasses import dataclass, replace
from math import ceil, floor

import torch
from torch import Tensor, nn

from .vision import encode_scene


def mask_bev(bev, mask_token, ratio_range, generator=None):
    """Replace exactly one independently sampled fraction of BEV tokens per scene."""
    low, high = ratio_range
    if not 0 <= low <= high < 1:
        raise ValueError("Expected 0 <= low <= high < 1 for the mask ratio")
    batch, tokens, _ = bev.shape
    ratios = torch.rand(batch, device=bev.device, generator=generator) * (high - low) + low
    lower, upper = ceil(low * tokens), floor(high * tokens)
    counts = (ratios * tokens).round().long()
    if lower <= upper:
        counts = counts.clamp(lower, upper)
    counts = counts.clamp(max=tokens - 1)
    order = torch.rand(batch, tokens, device=bev.device, generator=generator).argsort(dim=1)
    mask = order.argsort(dim=1) < counts[:, None]
    return torch.where(mask.unsqueeze(-1), mask_token, bev), mask


def future_bev_targets(encoder, frames, metadata=None):
    """Encode history windows ending at t+1 and t+2 in chronological order."""
    batch, horizons, history, cameras, channels, height, width = frames.shape
    if horizons != 2:
        raise ValueError("Expected two future history windows")
    if metadata is not None:
        if len(metadata) != horizons:
            raise ValueError("Provide one metadata batch per future window")
        if hasattr(encoder, "encode_bev"):
            return torch.stack([encoder.encode_bev(frames[:, i], metadata=item)
                                for i, item in enumerate(metadata)], dim=1)
        return torch.stack([encode_scene(encoder, frames[:, i], item).B
                            for i, item in enumerate(metadata)], dim=1)
    scene = encoder(frames.reshape(batch * horizons, history, cameras, channels, height, width))
    return scene.B.unflatten(0, (batch, horizons))


@dataclass
class SceneEdit:
    add: Tensor  # [batch], False means delete
    index: Tensor  # [batch], slot to delete
    new_trajectory: Tensor  # [batch, T, 2], absolute xy
    new_class: Tensor  # [batch], 0 = car, 1 = truck
    trajectory: Tensor  # [batch, T, 2], edited ego supervision


def apply_scene_edit(scene, edit, new_token, original_agents, original_valid):
    """Use one padded slot for additions; mask deleted agents individually."""
    valid = (original_valid.any(dim=-1) if scene.agent_valid is None else
             scene.agent_valid & original_valid.any(dim=-1))
    indices = torch.arange(scene.A.size(1), device=scene.A.device)
    keep = valid & (edit.add[:, None] | (indices != edit.index[:, None]))
    edited = replace(scene, A=torch.cat((scene.A, new_token[:, None]), dim=1),
                     agent_valid=torch.cat((keep, edit.add[:, None]), dim=1))
    agents = torch.cat((original_agents, edit.new_trajectory[:, None]), dim=1)
    active = torch.cat((original_valid & keep[..., None],
                        edit.add[:, None, None].expand(-1, 1, agents.size(2))), dim=1)
    return edited, agents, active


def decoder(in_width, hidden, out_width):
    return nn.Sequential(nn.Linear(in_width, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, out_width))
