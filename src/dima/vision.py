"""Shared scene encoder and vision-only forecasting."""

from dataclasses import dataclass
from importlib import import_module
from typing import Protocol

import torch
from torch import Tensor, nn


@dataclass
class BEAM:
    B: Tensor  # [batch, BEV rows * cols, width]
    E: Tensor  # [batch, 1, width]
    A: Tensor  # [batch, agents, width]
    M: Tensor  # [batch, map tokens, width]
    agent_valid: Tensor | None = None  # [batch, agents], True for usable tokens
    native: object = None  # Optional adapter-owned planning features.


class SceneEncoder(Protocol):
    def __call__(self, images: Tensor, *, metadata=None) -> BEAM: ...


def encoder_layer(width, heads):
    return nn.TransformerEncoderLayer(
        width, heads, dim_feedforward=width * 3, dropout=0.0,
        batch_first=True, norm_first=True, activation="gelu",
    )


class QueryPool(nn.Module):
    def __init__(self, tokens, width, heads):
        super().__init__()
        self.query = nn.Parameter(torch.randn(tokens, width) * 0.02)
        self.attend = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm = nn.LayerNorm(width)

    def forward(self, memory):
        queries = self.query.expand(memory.size(0), -1, -1)
        context, _ = self.attend(queries, memory, memory, need_weights=False)
        return self.norm(queries + context)


class TinySceneEncoder(nn.Module):
    """Temporal multi-camera query pooling for the synthetic VAD-style scaffold."""

    def __init__(self, config):
        super().__init__()
        width, heads = config["width"], config["heads"]
        self.time_frames = config["time_frames"]
        self.cameras = config["cameras"]
        self.backbone = nn.Sequential(
            nn.Conv2d(3, width // 2, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(width // 2, width, 3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.time_embedding = nn.Parameter(torch.randn(self.time_frames, width) * 0.02)
        self.camera_embedding = nn.Parameter(torch.randn(self.cameras, width) * 0.02)
        self.patch_embedding = nn.Parameter(torch.randn(4, width) * 0.02)
        rows, cols = config["bev_grid"]
        self.bev = QueryPool(rows * cols, width, heads)
        self.agents = QueryPool(config["agents"], width, heads)
        self.map = QueryPool(config["map_tokens"], width, heads)
        self.ego = QueryPool(1, width, heads)

    def forward(self, images, *, metadata=None):
        batch, frames, cameras, channels, _, _ = images.shape
        if not 1 <= frames <= self.time_frames or cameras != self.cameras or channels != 3:
            raise ValueError("Expected [batch, history<=time_frames, cameras, 3, H, W]")
        features = self.backbone(images.flatten(0, 2)).flatten(2).transpose(1, 2)
        features = features.reshape(batch, frames, cameras, 4, -1)
        features = (
            features + self.time_embedding[-frames:, None, None, :]
            + self.camera_embedding[:, None, :] + self.patch_embedding
        )
        bev = self.bev(features.flatten(1, 3))
        agents, road = self.agents(bev), self.map(bev)
        ego = self.ego(torch.cat((agents, road), dim=1))
        return BEAM(bev, ego, agents, road)


def _component(config, key, default):
    spec = config.get(key)
    if spec:
        module, factory = spec.split(":", 1)
        return getattr(import_module(module), factory)(config)
    return default(config)


def encode_scene(encoder, images, metadata=None):
    return encoder(images) if metadata is None else encoder(images, metadata=metadata)


@dataclass
class PlanningOutput:
    trajectory: Tensor
    penultimate_ego: Tensor
    agent_trajectories: Tensor
    map_points: Tensor
    agent_centers: Tensor | None = None


class PlanningTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config["width"]
        self.waypoints = config["waypoints"]
        if config["planner_layers"] < 2:
            raise ValueError("Planning Transformer needs at least two layers")
        self.layers = nn.ModuleList(
            encoder_layer(width, config["heads"]) for _ in range(config["planner_layers"])
        )
        self.ego_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, self.waypoints * 2))
        self.agent_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, self.waypoints * 2))
        self.map_head = nn.Linear(width, 2)

    def forward(self, scene):
        hidden = torch.cat((scene.E, scene.A, scene.M, scene.B), dim=1)
        padding = None
        if scene.agent_valid is not None:
            padding = torch.zeros(hidden.shape[:2], dtype=torch.bool, device=hidden.device)
            padding[:, 1:1 + scene.A.size(1)] = ~scene.agent_valid
        for i, layer in enumerate(self.layers):
            hidden = layer(hidden, src_key_padding_mask=padding)
            if i == len(self.layers) - 2:
                penultimate = hidden[:, 0]
        agent_end = 1 + scene.A.size(1)
        map_end = agent_end + scene.M.size(1)
        return PlanningOutput(
            self.ego_head(hidden[:, 0]).unflatten(-1, (self.waypoints, 2)),
            penultimate,
            self.agent_head(hidden[:, 1:agent_end]).unflatten(-1, (self.waypoints, 2)),
            self.map_head(hidden[:, agent_end:map_end]),
        )


class VisualPlanner(nn.Module):
    def __init__(self, config):
        super().__init__()
        if not config.get("encoder_factory") and config["variant"] not in {"vad_tiny", "vad_base"}:
            raise ValueError(f"Unsupported planner variant: {config['variant']}")
        self.encoder = _component(config, "encoder_factory", TinySceneEncoder)
        self.planner = _component(config, "planner_factory", PlanningTransformer)
        if hasattr(self.planner, "bind_encoder"):
            self.planner.bind_encoder(self.encoder)

    def forward(self, images, *, metadata=None):
        return self.planner(encode_scene(self.encoder, images, metadata)).trajectory
