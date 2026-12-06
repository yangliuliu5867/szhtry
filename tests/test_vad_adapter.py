import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from dima.adapters import vad
from dima.config import load_config
from dima.train import train_two_stages
from dima.vision import VisualPlanner


class MockHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_dims, self.fut_ts, self.ego_fut_mode = 8, 6, 3
        self.bev_h = self.bev_w = 2
        self.map_num_vec = 3
        self.pc_range = [-15, -30, -2, 15, 30, 2]
        self.bev_embedding = nn.Embedding(4, 8)
        self.agent_fus_mlp = nn.Linear(8, 8)
        self.lane_encoder = nn.Linear(8, 8)
        self.ego_map_decoder = nn.Linear(8, 8)
        self.ego_fut_decoder = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 36))
        self.history_calls = []

    def forward(self, feats, metadata, prev_bev=None, only_bev=False):
        current = feats[0][:, :1] + self.bev_embedding.weight
        if prev_bev is not None:
            current = current + prev_bev
        if only_bev:
            self.history_calls.append(metadata[0]["can_bus"].copy())
            return current
        batch = len(current)
        self.agent_fus_mlp(current)
        self.lane_encoder(current[:, :3])
        ego = self.ego_map_decoder(current[:, :1].transpose(0, 1)).transpose(0, 1)
        offline = self.ego_fut_decoder(torch.cat((ego, ego), dim=-1))
        assert offline.shape == (batch, 1, 36)
        return {
            "bev_embed": current.transpose(0, 1),
            "all_cls_scores": current.new_tensor([[[1], [2], [3], [4]]]).expand(batch, -1, -1)[None],
            "all_bbox_preds": current.new_tensor([[[0, 0], [0, 1], [0, 2], [0, 3]]]).expand(batch, -1, -1)[None],
            "all_traj_preds": current.new_zeros(1, batch, 4, 2, 12),
            "all_traj_cls_scores": current.new_zeros(1, batch, 4, 2),
            "map_all_pts_preds": current.new_full((1, batch, 3, 2, 2), 0.5),
        }


class MockDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.img_backbone = nn.Linear(3, 8)
        self.img_neck = nn.Linear(8, 8)
        self.pts_bbox_head = MockHead()

    def extract_img_feat(self, images, metadata):
        batch = len(images)
        if batch == 1:
            images.squeeze_()
            images = images.unsqueeze(0)
        return [self.img_neck(self.img_backbone(images.mean(dim=(-1, -2))))]


@pytest.fixture
def mock_config(config, monkeypatch):
    monkeypatch.setattr(vad, "_official_detector", lambda _: MockDetector())
    config["vision"].update(
        width=8, bev_grid=[1, 1], agents=2, map_tokens=3,
        encoder_factory="dima.adapters.vad:make_encoder", planner_factory="dima.adapters.vad:make_planner",
    )
    return config


def inputs(batch):
    lidar_to_ego = np.array([[0, 1, 0, 1], [-1, 0, 0, 2], [0, 0, 1, 0], [0, 0, 0, 1]])
    frames = [
        {"ego_to_world": np.eye(4), "lidar_to_ego": lidar_to_ego, "ego_rotation": [1, 0, 0, 0],
         "sample_token": str(i), "lidar2img": np.broadcast_to(np.eye(4), (6, 4, 4))}
        for i in range(2)
    ]
    frames[1]["ego_to_world"][0, 3] = 2
    return torch.rand(batch, 2, 6, 3, 16, 16), [
        {"frames": frames, "command": i} for i in range(batch)
    ]


def test_vad_key_mapping_and_phase1_skip(mock_config, tmp_path):
    visual = VisualPlanner(mock_config["vision"])
    original = MockDetector().state_dict()
    state = {f"module.model.{key}": value for key, value in original.items()
             if not key.startswith("pts_bbox_head.ego_fut_decoder.")}
    state["module.pts_bbox_head.ego_fut_decoder.2.bias"] = torch.ones(37)
    state["module.pts_bbox_head.ego_fut_decoder.0.bias"] = torch.ones(16)
    state["module.unused"] = torch.zeros(1)
    report = vad.load_vad_checkpoint(visual, {"state_dict": state}, minimum_coverage=0.95)
    assert report.shape_mismatches["planner.ego_fut_decoder.2.bias"] == {"model": [36], "checkpoint": [37]}
    assert report.unexpected == ["module.unused"]
    assert "encoder.detector.pts_bbox_head.bev_embedding.weight" in report.loaded
    torch.testing.assert_close(visual.planner.ego_fut_decoder[0].bias, torch.ones(16))
    torch.testing.assert_close(visual.encoder.detector.img_backbone.weight, original["img_backbone.weight"])
    with pytest.raises(ValueError, match="coverage below"):
        vad.load_vad_checkpoint(visual, {"state_dict": {}}, minimum_coverage=0.95)

    path = tmp_path / "official.pth"
    torch.save({"state_dict": state}, path)
    mock_config["train"].update(phase1_checkpoint=str(path), phase1_steps=100, phase2_steps=0)
    mock_config["ablation"] = dict.fromkeys(mock_config["ablation"], False)
    output = tmp_path / "joint.pt"
    train_two_stages(mock_config, lambda *_: pytest.fail("phase 1 should be skipped"), output)
    assert output.exists()
    assert json.loads(output.with_suffix(".vad-load.json").read_text()) == report.as_dict()


@pytest.mark.parametrize("batch", (1, 2))
def test_vad_beam_and_gradients(mock_config, batch):
    mock_config["vision"]["gradient_checkpointing"] = True
    visual = VisualPlanner(mock_config["vision"])
    with torch.no_grad():
        decoder = visual.planner.ego_fut_decoder[-1]
        decoder.weight.zero_()
        values = torch.tensor([[0., 1.], [0., 2.], [0., 3.]]).repeat_interleave(6, 0)
        decoder.bias.copy_(values.flatten())
    images, metadata = inputs(batch)
    scene = visual.encoder(images, metadata=metadata)
    assert [item.shape for item in (scene.B, scene.E, scene.A, scene.M)] == [
        (batch, 1, 8), (batch, 1, 8), (batch, 2, 8), (batch, 3, 8),
    ]
    assert scene.agent_valid.all()
    plan = visual.planner(scene)
    torch.testing.assert_close(plan.trajectory[:, -1], torch.tensor([[6., 0.], [12., 0.]])[:batch])
    torch.testing.assert_close(plan.agent_centers[0], torch.tensor([[4., 2.], [3., 2.]]))
    torch.testing.assert_close(plan.map_points[0], torch.tensor([[1., 2.]]).expand(3, -1))
    assert plan.penultimate_ego.shape == (batch, 8)
    before = len(visual.encoder.detector.pts_bbox_head.history_calls)
    torch.testing.assert_close(visual.encoder.encode_bev(images, metadata=metadata), scene.B)
    assert len(visual.encoder.detector.pts_bbox_head.history_calls) == before + 2
    (plan.trajectory.mean() + plan.penultimate_ego.mean()).backward()
    assert visual.encoder.detector.img_backbone.weight.grad is not None
    assert decoder.weight.grad is not None
    assert not visual.encoder.detector.pts_bbox_head.ego_fut_decoder._forward_pre_hooks
    with pytest.raises(ValueError, match="six calibrated cameras"):
        visual(images)


def test_optional_dependencies_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "mmcv", None)
    config = load_config(Path("configs/vad_tiny_4090.yaml"))
    with pytest.raises(RuntimeError, match="mmcv-full.*compiled CUDA ops"):
        VisualPlanner(config["vision"])


def test_grid_mask_numpy_rng_replays_without_advancing_global_state():
    state = np.random.get_state()
    try:
        _, replay = vad._grid_mask_rng()
        expected = np.random.random(8)
        current = np.random.get_state()
        with replay:
            np.testing.assert_array_equal(np.random.random(8), expected)
        advanced = np.random.random(8)
        np.random.set_state(current)
        np.testing.assert_array_equal(np.random.random(8), advanced)
    finally:
        np.random.set_state(state)
