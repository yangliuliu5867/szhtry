"""Bridge the official VADv1 detector and planning decoder to DiMA's BEAM."""

from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from importlib import import_module
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..vision import BEAM, PlanningOutput

OFFICIAL_CONFIG = {"vad_tiny": "VAD_tiny_stage_2.py", "vad_base": "VAD_base_stage_2.py"}
DECODER_PREFIX = "pts_bbox_head.ego_fut_decoder."
KEY_PREFIXES = (
    (DECODER_PREFIX, "planner.ego_fut_decoder."),
    ("img_backbone.", "encoder.detector.img_backbone."),
    ("img_neck.", "encoder.detector.img_neck."),
    ("pts_bbox_head.", "encoder.detector.pts_bbox_head."),
)


@dataclass
class LoadReport:
    loaded: list[str]
    missing: list[str]
    unexpected: list[str]
    shape_mismatches: dict
    group_coverage: dict

    def as_dict(self):
        return asdict(self)


def load_vad_checkpoint(visual, checkpoint_source, *, minimum_coverage=0.0, trusted=False):
    if isinstance(checkpoint_source, (str, Path)):
        payload = torch.load(checkpoint_source, map_location="cpu", weights_only=not trusted)
    else:
        payload = checkpoint_source
    source = payload.get("state_dict", payload.get("model", payload))
    expected = visual.state_dict()
    matches, unexpected, shape_mismatches = {}, [], {}
    for name, value in source.items():
        original = name
        while name.startswith(("module.", "model.")):
            name = name.partition(".")[2]
        for external, internal in KEY_PREFIXES:
            if name.startswith(external):
                name = internal + name[len(external):]
                break
        if name not in expected or not isinstance(value, torch.Tensor):
            unexpected.append(original)
        elif value.shape != expected[name].shape:
            shape_mismatches[name] = {"checkpoint": list(value.shape), "model": list(expected[name].shape)}
        elif name in matches:
            raise ValueError(f"Duplicate VAD checkpoint mapping for {name}")
        else:
            matches[name] = value
    missing = sorted(expected.keys() - matches.keys())
    groups = {}
    for _, prefix in KEY_PREFIXES:
        names = [key for key in expected if key.startswith(prefix)]
        if names:
            total = sum(expected[key].numel() for key in names)
            groups[prefix.rstrip(".")] = (
                sum(expected[key].numel() for key in names if key in matches) / max(1, total)
            )
    # Stage 1 of upstream VAD uses zero planner loss. Permit a fresh ego decoder.
    essential = {key: value for key, value in groups.items() if key.startswith("encoder.")}
    if minimum_coverage and (not essential or min(essential.values()) < minimum_coverage):
        raise ValueError(f"VAD checkpoint coverage below {minimum_coverage:.0%}: {essential}; "
                         f"{len(shape_mismatches)} shape mismatches")
    visual.load_state_dict(matches, strict=False)
    return LoadReport(sorted(matches), missing, sorted(unexpected), shape_mismatches, groups)


def _official_detector(config):
    try:
        from mmcv import Config
        from mmcv.ops import MultiScaleDeformableAttention  # noqa: F401
        from mmdet3d.models import build_model
    except (ImportError, OSError, RuntimeError, AssertionError) as exc:
        raise RuntimeError("Official VADv1 needs mmcv-full 1.x with compiled CUDA ops and a "
                           "compatible mmdet/mmdet3d stack. See docs/SERVER_MIGRATION.md. "
                           f"Dependency check failed: {exc}") from exc
    variant = config["variant"]
    if variant not in OFFICIAL_CONFIG:
        raise ValueError(f"Unknown official VAD variant: {variant}")
    root = Path(config["vad_repo"]).expanduser().resolve()
    path = Path(config.get("vad_config") or root / "projects/configs/VAD" / OFFICIAL_CONFIG[variant])
    if not path.is_file():
        raise FileNotFoundError(f"VAD model config missing: {path}. Set vision.vad_repo or vision.vad_config.")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        import_module("projects.mmdet3d_plugin")
        cfg = Config.fromfile(str(path))
        cfg.model.pretrained = None
        detector = build_model(cfg.model, train_cfg=cfg.get("train_cfg"), test_cfg=cfg.get("test_cfg"))
        detector.init_weights()
    except (ImportError, OSError, RuntimeError, AssertionError) as exc:
        raise RuntimeError(f"Could not initialize official VAD using {path}: {exc}") from exc
    return detector


class _EgoFeatures(nn.Module):
    """Keep upstream forward's output contract while moving the MLP to the planner."""

    def __init__(self, modes, waypoints):
        super().__init__()
        self.channels = modes * waypoints * 2

    def forward(self, features):
        return features.new_zeros((*features.shape[:-1], self.channels))


@dataclass
class VADFeatures:
    ego: torch.Tensor
    modes: torch.Tensor
    lidar_to_ego: torch.Tensor
    agent_centers: torch.Tensor
    agent_offsets: torch.Tensor
    map_points: torch.Tensor


def _img_metas(samples, frame_index, shape, cameras, *, previous):
    metadata = []
    for sample in samples:
        frame = sample["frames"][frame_index]
        pose = frame["ego_to_world"]
        angle = np.arctan2(pose[1, 0], pose[0, 0]) % (2 * np.pi)
        bus = np.zeros(18, dtype=np.float32)
        bus[3:7] = frame["ego_rotation"]
        bus[-2] = angle
        if previous:
            prev = sample["frames"][frame_index - 1]["ego_to_world"]
            bus[:3] = pose[:3, 3] - prev[:3, 3]
            delta = angle - np.arctan2(prev[1, 0], prev[0, 0])
            bus[-1] = (np.degrees(delta) + 180) % 360 - 180
        if (status := frame.get("ego_status")) is not None:
            bus[7:16] = [*status["acceleration"], *status["rotation_rate"], *status["velocity"]]
        metadata.append({"lidar2img": frame["lidar2img"], "can_bus": bus,
                         "img_shape": [shape] * cameras, "pad_shape": [shape] * cameras,
                         "scene_token": sample.get("scene_token"), "sample_idx": frame["sample_token"]})
    return metadata


def _select(tokens, indices):
    return tokens.gather(1, indices[..., None].expand(-1, -1, tokens.size(-1)))


def _grid_mask_rng():
    """Replay NumPy's RNG for the upstream image augmentation during recompute."""
    original = np.random.get_state()

    @contextmanager
    def replay():
        current = np.random.get_state()
        np.random.set_state(original)
        try:
            yield
        finally:
            np.random.set_state(current)

    return nullcontext(), replay()


class VADEncoder(nn.Module):
    def __init__(self, config, detector):
        super().__init__()
        self.detector = detector
        self.width, self.agents, self.map_tokens = (config[key] for key in ("width", "agents", "map_tokens"))
        self.bev_grid = tuple(config["bev_grid"])
        self.gradient_checkpointing = config.get("gradient_checkpointing", False)
        self.agent_threshold = config.get("vad_agent_threshold", 0.05)
        self.register_buffer("bgr_mean", torch.tensor([103.53, 116.28, 123.675])[None, None, :, None, None],
                             persistent=False)
        head = detector.pts_bbox_head
        if self.width != head.embed_dims or config["waypoints"] != head.fut_ts or self.agents < 1:
            raise ValueError("vision width, waypoints and agent count must match the VAD head contract")
        if self.map_tokens != head.map_num_vec:
            raise ValueError("vision.map_tokens must match the official VAD map vector count")

    def _forward_head(self, images, metadata, previous):
        head = self.detector.pts_bbox_head
        captured = {}

        def capture(name, module, *, pre=False):
            if pre:
                return module.register_forward_pre_hook(lambda _, args: captured.update({name: args[0]}))
            return module.register_forward_hook(lambda _, args, output: captured.update({name: output}))

        handles = [
            capture("agents", head.agent_fus_mlp), capture("lanes", head.lane_encoder),
            capture("ego_tokens", head.ego_map_decoder), capture("ego_input", head.ego_fut_decoder, pre=True),
        ]
        try:
            # Upstream squeezes the image tensor in-place for batch size one.
            features = self.detector.extract_img_feat(images.clone() if len(images) == 1 else images, metadata)
            output = head(features, metadata, prev_bev=previous)
        finally:
            for handle in handles:
                handle.remove()
        return output, captured

    def _visual_input(self, images):
        height, width = images.shape[-2:]
        bgr = images[:, :, [2, 1, 0]].float() * 255 - self.bgr_mean
        return F.pad(bgr, (0, -width % 32, 0, -height % 32))

    def _encode(self, images, metadata, *, bev_only=False):
        batch, steps, cameras, *_ = images.shape
        if (metadata is None or len(metadata) != batch or cameras != 6
                or any(len(sample.get("frames", ())) != steps for sample in metadata)):
            raise ValueError("Official VAD requires six calibrated cameras and metadata for every history frame")
        head = self.detector.pts_bbox_head
        previous = None
        # Legacy deformable-attention CUDA ops require float32.
        with torch.autocast(images.device.type, enabled=False):
            was_training = self.detector.training
            if steps > 1:
                self.detector.eval()
                try:
                    with torch.no_grad():
                        for i in range(steps - 1):
                            frame = self._visual_input(images[:, i])
                            metas = _img_metas(metadata, i, (*frame.shape[-2:], 3), cameras, previous=i > 0)
                            features = self.detector.extract_img_feat(frame, metas)
                            previous = head(features, metas, prev_bev=previous, only_bev=True)
                finally:
                    self.detector.train(was_training)
            frame = self._visual_input(images[:, -1])
            metas = _img_metas(metadata, steps - 1, (*frame.shape[-2:], 3), cameras, previous=steps > 1)
            if bev_only:
                features = self.detector.extract_img_feat(frame, metas)
                return self._pool_bev(head(features, metas, prev_bev=previous, only_bev=True))
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                output, captured = checkpoint(self._forward_head, frame, metas, previous, use_reentrant=False,
                                              context_fn=_grid_mask_rng)
            else:
                output, captured = self._forward_head(frame, metas, previous)
        bev = output["bev_embed"].transpose(0, 1)
        if bev.shape != (batch, head.bev_h * head.bev_w, self.width):
            raise ValueError(f"Unexpected official VAD BEV layout {tuple(bev.shape)}")
        bev = self._pool_bev(bev)
        scores = output["all_cls_scores"][-1].sigmoid().amax(-1)
        if self.agents > scores.size(1):
            raise ValueError("vision.agents exceeds the official VAD object query count")
        confidence, indices = scores.topk(self.agents)
        centers = _select(output["all_bbox_preds"][-1][..., :2], indices)
        offsets = output["all_traj_preds"][-1].unflatten(-1, (head.fut_ts, 2))
        modes = output["all_traj_cls_scores"][-1].argmax(-1)
        offsets = offsets.gather(2, modes[..., None, None, None].expand(-1, -1, 1, head.fut_ts, 2)).squeeze(2)
        offsets = offsets.gather(1, indices[..., None, None].expand(-1, -1, head.fut_ts, 2))
        normalized = output["map_all_pts_preds"][-1].mean(dim=-2)
        low = normalized.new_tensor(head.pc_range[:2])
        high = normalized.new_tensor(head.pc_range[3:5])
        command = torch.tensor([sample.get("command", 2) for sample in metadata], device=bev.device,
                               dtype=torch.long)
        extrinsics = bev.new_tensor(np.stack([sample["frames"][-1]["lidar_to_ego"] for sample in metadata]))
        native = VADFeatures(captured["ego_input"], command, extrinsics, centers, offsets,
                             normalized * (high - low) + low)
        return BEAM(bev, captured["ego_tokens"].transpose(0, 1), _select(captured["agents"], indices),
                    captured["lanes"], confidence >= self.agent_threshold, native)

    def _pool_bev(self, bev):
        head = self.detector.pts_bbox_head
        if self.bev_grid == (head.bev_h, head.bev_w):
            return bev
        grid = bev.transpose(1, 2).reshape(len(bev), self.width, head.bev_h, head.bev_w)
        return F.adaptive_avg_pool2d(grid, self.bev_grid).flatten(2).transpose(1, 2)

    def forward(self, images, *, metadata=None):
        return self._encode(images, metadata)

    def encode_bev(self, images, *, metadata):
        return self._encode(images, metadata, bev_only=True)


class VADPlanner(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.waypoints, self.width = config["waypoints"], config["width"]

    def bind_encoder(self, encoder):
        head = encoder.detector.pts_bbox_head
        self.ego_fut_decoder = head.ego_fut_decoder
        channels = self.ego_fut_decoder[-1].in_features
        self.penultimate_projection = nn.Linear(channels, self.width) if channels != self.width else nn.Identity()
        self.modes = head.ego_fut_mode
        head.ego_fut_decoder = _EgoFeatures(self.modes, self.waypoints)

    def forward(self, scene):
        if not isinstance(scene.native, VADFeatures):
            raise ValueError("VADPlanner needs BEAM from VADEncoder")
        native = scene.native
        hidden = self.ego_fut_decoder[:-1](native.ego[:, 0])
        offsets = self.ego_fut_decoder[-1](hidden).unflatten(-1, (self.modes, self.waypoints, 2))
        selected = offsets[torch.arange(len(offsets), device=offsets.device), native.modes]
        rotation = native.lidar_to_ego[:, :2, :2].transpose(1, 2)
        translation = native.lidar_to_ego[:, None, :2, 3]
        # Offsets describe displacement from the current origin, so use rotation only.
        ego = selected.float().cumsum(dim=-2) @ rotation
        agents = native.agent_offsets.cumsum(dim=-2) + native.agent_centers[:, :, None]
        agents = agents @ rotation[:, None] + translation[:, :, None]
        return PlanningOutput(ego, self.penultimate_projection(hidden), agents,
                              native.map_points @ rotation + translation,
                              native.agent_centers @ rotation + translation)


def make_encoder(config):
    return VADEncoder(config, _official_detector(config))


def make_planner(config):
    return VADPlanner(config)
