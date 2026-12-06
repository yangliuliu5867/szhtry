from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from dima.config import ABLATIONS, load_config
from dima.language import ByteTokenizer, tokenize_qa, upsample_tokens
from dima.losses import collision_penalty, feature_kl
from dima.model import DiMA, TeacherBranch
from dima.surrogates import apply_scene_edit, future_bev_targets, mask_bev
from dima.synthetic import synthetic_batch, synthetic_beam
from dima.vision import BEAM, VisualPlanner


def test_image_to_beam_and_projections(config):
    batch = synthetic_batch(config["vision"], 2, 10)
    visual = VisualPlanner(config["vision"])
    scene = visual.encoder(batch.images)
    assert [tensor.shape for tensor in (scene.B, scene.E, scene.A, scene.M)] == [
        (2, 16, 32), (2, 1, 32), (2, 6, 32), (2, 4, 32),
    ]
    plan = visual.planner(scene)
    assert plan.trajectory.shape == (2, 6, 2)
    assert plan.agent_trajectories.shape == (2, 6, 6, 2)
    assert plan.penultimate_ego.shape == (2, 32)
    teacher = TeacherBranch(config)
    projected = teacher.project(scene)
    assert {name: value.shape for name, value in projected.items()} == {
        "B": (2, 8, 48), "E": (2, 1, 48), "A": (2, 3, 48), "M": (2, 2, 48),
    }
    assert len({id(module.queries) for module in teacher.projectors.values()}) == 4
    assert upsample_tokens(projected["A"], scene.A.size(1)).shape == (2, 6, 48)
    assert torch.isfinite(teacher.project(replace(
        scene, agent_valid=torch.zeros(2, 6, dtype=torch.bool),
    ))["A"]).all()


def test_causal_qa_and_answer_mask(config):
    language = TeacherBranch(config).language.eval()
    prefix = torch.randn(2, 4, 48)
    text = tokenize_qa([("a? ", "yes"), ("b? ", "no")], ByteTokenizer(), "cpu")
    assert (text.labels[:, :4] == -100).all()
    assert text.labels[1, -1].item() == -100 and not text.valid[1, -1]
    original = language(prefix, text)
    alternate = tokenize_qa([("a? ", "yet"), ("b? ", "no")], ByteTokenizer(), "cpu")
    changed = language(prefix, alternate)
    torch.testing.assert_close(original.answer_logits[:, :7], changed.answer_logits[:, :7])
    torch.testing.assert_close(original.penultimate[:, :4], language(prefix).penultimate)


def test_bev_mask_and_full_reconstruction(config):
    scene = synthetic_beam(config["vision"])
    teacher = TeacherBranch(config)
    masked, mask = mask_bev(scene.B, teacher.mask_token, (0.2, 0.4),
                             torch.Generator().manual_seed(4))
    assert ((4 <= mask.sum(1)) & (mask.sum(1) <= 6)).all()
    torch.testing.assert_close(masked[~mask], scene.B[~mask])
    assert (masked[mask] == 0).all()
    reconstruction = teacher.decode_reconstruction(teacher.project(replace(scene, B=masked)))
    assert reconstruction.shape == scene.B.shape
    F.mse_loss(reconstruction, scene.B).backward()
    assert teacher.mask_token.grad.abs().sum() > 0
    assert teacher.recon_head[-1].weight.grad.abs().sum() > 0


def test_future_pair_windows_and_forecast(config):
    batch = synthetic_batch(config["vision"], 2, 12)
    torch.testing.assert_close(batch.future_images[:, 0, 0], batch.images[:, -1])
    torch.testing.assert_close(batch.future_images[:, 1, 0], batch.future_images[:, 0, -1])

    def last_frame(images):
        B = images[:, -1, 0, :, 0, 0].unsqueeze(1)
        return BEAM(B, B, B, B)

    targets = future_bev_targets(last_frame, batch.future_images)
    torch.testing.assert_close(targets[:, 0], last_frame(batch.future_images[:, 0]).B)
    torch.testing.assert_close(targets[:, 1], last_frame(batch.future_images[:, 1]).B)

    def calibrated(images, *, metadata):
        output = last_frame(images)
        return replace(output, B=output.B + metadata)

    calibrated_targets = future_bev_targets(calibrated, batch.future_images, (1, 2))
    torch.testing.assert_close(calibrated_targets, targets + torch.tensor([1, 2])[None, :, None, None])
    model = DiMA(config)
    forecast = model.teacher.decode_future(model.teacher.project(model.visual.encoder(batch.images)))
    assert forecast.shape == (2, 2, 16, 32)
    assert not torch.allclose(forecast[:, 0], forecast[:, 1])
    losses = model(batch)
    target = future_bev_targets(model.visual.encoder, batch.future_images)
    expected = F.mse_loss(forecast[:, 0], target[:, 0]) + F.mse_loss(forecast[:, 1], target[:, 1])
    torch.testing.assert_close(losses["future"], expected)


@pytest.mark.parametrize("detach", (False, True))
def test_kl_direction_and_teacher_gradient(detach):
    teacher = torch.tensor([[0.0, 2.0, -1.5]], requires_grad=True)
    student = torch.tensor([[2.0, 0.5, 0.0]], requires_grad=True)
    T = 1.5
    p = (teacher / T).softmax(-1)
    q = (student / T).softmax(-1)
    loss = feature_kl(teacher, student, T, detach_teacher=detach)
    torch.testing.assert_close(loss, (p * (p.log() - q.log())).sum() * T ** 2)
    assert not torch.isclose(loss, (q * (q.log() - p.log())).sum() * T ** 2)
    loss.backward()
    assert student.grad.abs().sum() > 0
    if detach:
        assert teacher.grad is None
    else:
        assert teacher.grad.abs().sum() > 0


def test_distillation_reaches_student_and_shared_encoder(config):
    config["ablation"] = {key: key == "distill" for key in config["ablation"]}
    batch = synthetic_batch(config["vision"], 2, 3)
    model = DiMA(config)
    model(batch)["distill"].backward()
    assert model.visual.encoder.backbone[0].weight.grad.abs().sum() > 0
    assert model.visual.planner.layers[-2].linear1.weight.grad.abs().sum() > 0
    assert model.visual.planner.layers[-1].linear1.weight.grad is None
    assert model.teacher.student_projection.weight.grad.abs().sum() > 0
    assert model.teacher.language.layers[-2].linear1.weight.grad is None


def test_edit_add_remove_collision_and_gradients(config):
    batch = synthetic_batch(config["vision"], 2, 10)
    scene = synthetic_beam(config["vision"])
    token = torch.ones_like(scene.A[:, 0])
    edited, agents, active = apply_scene_edit(scene, batch.edit, token, batch.agents, batch.agent_valid)
    assert edited.agent_valid[:, -1].tolist() == [True, False]
    assert edited.agent_valid[:, 0].tolist() == [True, False]
    torch.testing.assert_close(edited.A[:, -1], token)
    original = batch.ego.clone().requires_grad_()
    collision = collision_penalty(original, agents, active, 1.5)
    assert collision.item() > 0
    collision.backward()
    assert original.grad[0].abs().sum() > 0
    assert original.grad[1].abs().sum() == 0
    assert collision_penalty(batch.edit.trajectory, agents, active, 1.5).item() == pytest.approx(0)
    model = DiMA(config)
    losses = model(batch)
    (losses["edit_plan"] + losses["edit_vqa"]).backward()
    assert model.teacher.agent_insert.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("level", ABLATIONS)
def test_ablation_switches(level):
    path = Path(__file__).parents[1] / "configs/vad_tiny_local.yaml"
    config = load_config(path, level)
    model = DiMA(config)
    batch = synthetic_batch(config["vision"], 2, 4)
    losses = model(batch)
    keys = ("vqa", "distill", "recon", "future", "edit_vqa")
    index = ABLATIONS.index(level)
    assert all((key in losses) == (i < index) for i, key in enumerate(keys))
    assert (model.teacher is None) == (index == 0)
    assert torch.isfinite(losses["total"])


def test_server_config_inherits_and_base_visual_runs():
    path = Path(__file__).parents[1] / "configs/vad_base_server.yaml"
    config = load_config(path, "baseline")
    assert config["teacher"]["backend"] == "llava"
    assert config["distill"]["axis"] == -1
    assert config["vision"]["encoder_factory"] == "dima.adapters.vad:make_encoder"
    # Exercise the inherited-width scaffold without loading the optional CUDA detector.
    config["vision"].update(encoder_factory=None, planner_factory=None, image_size=16)
    model = DiMA(config)
    images = synthetic_batch(config["vision"], 1, 4).images
    assert model.visual(images).shape == (1, 6, 2)


@pytest.mark.parametrize("task", ("vqa", "recon", "future", "scene_edit"))
def test_each_surrogate_runs_independently(config, task):
    config["ablation"] = {key: key == task for key in config["ablation"]}
    batch = synthetic_batch(config["vision"], 1, 4)
    losses = DiMA(config)(batch)
    key = "edit_vqa" if task == "scene_edit" else task
    assert key in losses and torch.isfinite(losses[key])
    losses["total"].backward()
