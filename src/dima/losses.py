"""Feature distillation and differentiable planning losses."""

import torch
from torch.nn import functional as F


def feature_kl(teacher, student, temperature, axis=-1, detach_teacher=True):
    """KL(teacher || student) over feature logits; average other dimensions."""
    if teacher.shape != student.shape or temperature <= 0:
        raise ValueError("KL requires matching shapes and positive temperature")
    if detach_teacher:
        teacher = teacher.detach()
    teacher_log = F.log_softmax(teacher.float() / temperature, dim=axis)
    student_log = F.log_softmax(student.float() / temperature, dim=axis)
    terms = F.kl_div(student_log, teacher_log, reduction="none", log_target=True)
    return terms.sum(dim=axis).mean() * temperature ** 2


def masked_l1(prediction, target, valid):
    error = (prediction - target).abs().mean(dim=-1)
    return torch.where(valid, error, 0).sum() / valid.sum().clamp_min(1)


def collision_penalty(ego, agents, valid, clearance, sample_valid=None):
    """Soft per-waypoint clearance against the closest active edited agent."""
    distance = torch.linalg.vector_norm(ego[:, None] - agents, dim=-1)
    penetration = (clearance - distance).clamp_min(0)
    worst = torch.where(valid, penetration.square(), 0).amax(dim=1)
    if sample_valid is None:
        return worst.mean()
    return torch.where(sample_valid[:, None], worst, 0).sum() / (
        sample_valid.sum().clamp_min(1) * worst.size(1)
    )
