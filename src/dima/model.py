"""Joint DiMA losses over a shared scene encoder."""

from dataclasses import replace
from math import prod

import torch
from torch import nn
from torch.nn import functional as F

from .language import QFormer, make_language, tokenize_qa, upsample_tokens
from .losses import collision_penalty, feature_kl, masked_l1
from .surrogates import apply_scene_edit, decoder, future_bev_targets, mask_bev
from .vision import VisualPlanner, encode_scene


def qa_loss(output, text, valid=None):
    logits = output.answer_logits.flatten(0, 1).float()
    labels = text.labels if valid is None else text.labels.masked_fill(~valid[:, None], -100)
    return F.cross_entropy(logits, labels.flatten(), reduction="sum") / labels.ne(-100).sum().clamp_min(1)


def align_agent_targets(plan, batch):
    """Match current VAD proposals to real actor tracks using mutual nearest centers."""
    if plan.agent_centers is None or batch.agent_centers is None:
        return batch
    with torch.no_grad():
        distances = torch.cdist(plan.agent_centers.float(), batch.agent_centers.float())
        distances = distances.masked_fill(~batch.agent_valid.any(-1)[:, None], torch.inf)
        distance, index = distances.min(dim=-1)
        nearest_proposal = distances.argmin(dim=1).gather(1, index)
        slots = torch.arange(index.size(1), device=index.device)[None]
        matched = (distance <= 4) & (nearest_proposal == slots)
        batch_index = torch.arange(len(index), device=index.device)[:, None]
        edit_matches = (index == batch.edit.index[:, None]) & matched
        edit_index = edit_matches.long().argmax(-1)
        edit_valid = batch.edit_valid
        if edit_valid is not None:
            edit_valid = edit_valid & (batch.edit.add | edit_matches.any(-1))
    return replace(batch, agents=batch.agents[batch_index, index],
                   agent_valid=batch.agent_valid[batch_index, index] & matched[..., None],
                   edit=replace(batch.edit, index=edit_index), edit_valid=edit_valid)


class TeacherBranch(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.tasks = config["ablation"]
        self.distill = config["distill"]
        self.surrogate = config["surrogate"]
        vision, language = config["vision"], config["teacher"]
        width, waypoints = vision["width"], vision["waypoints"]
        self.language = make_language({**language, "device": config["train"]["device"],
                                       "gradient_checkpointing": config["train"].get("gradient_checkpointing", False)})
        llm_width = self.language.width
        self.qa_max_length = 512
        if language["backend"] == "local":
            self.qa_max_length = min(self.qa_max_length, language["max_tokens"] -
                                     sum(language["qformer_queries"].values()))
        self.projectors = nn.ModuleDict({
            key: QFormer(width, llm_width, count, vision["heads"], language["qformer_layers"])
            for key, count in language["qformer_queries"].items()
        })
        if language["qformer_queries"]["E"] != 1:
            raise ValueError("Distillation currently expects one projected ego token")
        self.bev_tokens = prod(vision["bev_grid"])
        self.waypoints = waypoints
        if self.tasks["vqa"]:
            self.ego_head = decoder(llm_width, width, waypoints * 2)
            self.agent_head = decoder(llm_width, width, waypoints * 2)
        if self.tasks["distill"]:
            self.student_projection = nn.Linear(width, llm_width)
        if self.tasks["recon"]:
            self.mask_token = nn.Parameter(torch.zeros(1, 1, width))
            self.recon_head = decoder(llm_width, width, width)
        if self.tasks["future"]:
            self.forecast_queries = nn.Parameter(torch.randn(2, 1, llm_width) * 0.02)
            self.future_head = decoder(llm_width, width, width)
        if self.tasks["scene_edit"]:
            self.agent_insert = nn.Linear(waypoints * 2 + 2, width)
            self.edit_head = decoder(llm_width, width, waypoints * 2)

    def project(self, scene):
        return {
            "B": self.projectors["B"](scene.B), "E": self.projectors["E"](scene.E),
            "A": self.projectors["A"](scene.A, scene.agent_valid), "M": self.projectors["M"](scene.M),
        }

    def decode_reconstruction(self, tokens):
        prefix = torch.cat((tokens["E"], tokens["A"], tokens["M"], tokens["B"]), dim=1)
        hidden = self.language(prefix).penultimate[:, -tokens["B"].size(1):]
        return self.recon_head(upsample_tokens(hidden, self.bev_tokens))

    def decode_future(self, tokens):
        bev = tokens["B"]
        copies = (bev[:, None] + self.forecast_queries).flatten(1, 2)
        prefix = torch.cat((tokens["A"], tokens["M"], bev, tokens["E"], copies), dim=1)
        hidden = self.language(prefix).penultimate[:, -copies.size(1):]
        separated = hidden.reshape(-1, bev.size(1), hidden.size(-1))
        forecasts = self.future_head(upsample_tokens(separated, self.bev_tokens))
        return forecasts.unflatten(0, (bev.size(0), 2))

    def _edited_losses(self, scene, batch):
        edit = batch.edit
        class_vector = F.one_hot(edit.new_class, num_classes=2).to(scene.A.dtype)
        token = self.agent_insert(torch.cat((edit.new_trajectory.flatten(1), class_vector), dim=1))
        edited, agents, active = apply_scene_edit(scene, edit, token, batch.agents, batch.agent_valid)
        tokens = self.project(edited)
        prefix = torch.cat((tokens["B"], tokens["M"], tokens["E"], tokens["A"]), dim=1)
        text = tokenize_qa(batch.edit_qa, self.language.tokenizer, prefix.device, max_length=self.qa_max_length)
        output = self.language(prefix, text)
        hidden = output.penultimate[:, prefix.size(1) - tokens["A"].size(1):prefix.size(1)]
        slots = upsample_tokens(hidden, edited.A.size(1))
        valid = edited.agent_valid.unsqueeze(-1)
        pooled = torch.where(valid, slots, 0).sum(1) / valid.sum(1).clamp_min(1)
        trajectory = self.edit_head(pooled).unflatten(-1, (self.waypoints, 2))
        valid_ego = batch.ego_valid
        if batch.edit_valid is not None:
            valid_ego = valid_ego & batch.edit_valid[:, None]
        return {
            "edit_vqa": qa_loss(output, text, batch.edit_valid),
            "edit_plan": masked_l1(trajectory, edit.trajectory, valid_ego),
            "edit_collision": collision_penalty(
                trajectory, agents, active & valid_ego[:, None],
                self.surrogate["collision_clearance_m"],
                sample_valid=batch.edit_valid,
            ),
        }

    def forward(self, scene, plan, batch, encoder):
        losses = {}
        if any(self.tasks[key] for key in ("vqa", "distill", "future")):
            tokens = self.project(scene)
        if self.tasks["vqa"] or self.tasks["distill"]:
            prefix = torch.cat((tokens["B"], tokens["M"], tokens["A"], tokens["E"]), dim=1)
            text = None
            if self.tasks["vqa"]:
                text = tokenize_qa(batch.qa, self.language.tokenizer, prefix.device, max_length=self.qa_max_length)
            output = self.language(prefix, text)
            ego_hidden = output.penultimate[:, prefix.size(1) - 1]
            if self.tasks["distill"]:
                losses["distill"] = feature_kl(
                    ego_hidden, self.student_projection(plan.penultimate_ego), **self.distill,
                )
            if text is not None:
                losses["vqa"] = qa_loss(output, text)
                trajectory = self.ego_head(ego_hidden).unflatten(-1, (self.waypoints, 2))
                losses["teacher_plan"] = masked_l1(trajectory, batch.ego, batch.ego_valid)
                length = tokens["A"].size(1)
                agents = output.penultimate[:, prefix.size(1) - 1 - length:prefix.size(1) - 1]
                agents = self.agent_head(upsample_tokens(agents, scene.A.size(1)))
                losses["teacher_agents"] = masked_l1(
                    agents.unflatten(-1, (self.waypoints, 2)), batch.agents, batch.agent_valid,
                )
        detach = self.surrogate["detach_bev_targets"]
        if self.tasks["recon"]:
            masked, _ = mask_bev(scene.B, self.mask_token, self.surrogate["mask_ratio"])
            predicted = self.decode_reconstruction(self.project(replace(scene, B=masked)))
            losses["recon"] = F.mse_loss(predicted, scene.B.detach() if detach else scene.B)
        if self.tasks["future"]:
            predicted = self.decode_future(tokens)
            with torch.set_grad_enabled(torch.is_grad_enabled() and not detach):
                target = future_bev_targets(encoder, batch.future_images, batch.future_metadata)
            losses["future"] = (predicted - target).square().mean(dim=(0, 2, 3)).sum()
        if self.tasks["scene_edit"]:
            losses.update(self._edited_losses(scene, batch))
        return losses


class DiMA(nn.Module):
    def __init__(self, config, visual=None):
        super().__init__()
        self.visual = VisualPlanner({
            **config["vision"], "gradient_checkpointing": config["train"].get("gradient_checkpointing", False),
        }) if visual is None else visual
        self.weights = config["weights"]
        self.teacher = TeacherBranch(config) if any(config["ablation"].values()) else None

    def forward(self, batch, *, joint=True):
        scene = encode_scene(self.visual.encoder, batch.images, batch.scene_metadata)
        plan = self.visual.planner(scene)
        batch = align_agent_targets(plan, batch)
        map_loss = (F.l1_loss(plan.map_points, batch.map_points) if batch.map_valid is None else
                    masked_l1(plan.map_points, batch.map_points, batch.map_valid))
        losses = {
            "plan": masked_l1(plan.trajectory, batch.ego, batch.ego_valid),
            "agents": masked_l1(plan.agent_trajectories, batch.agents, batch.agent_valid),
            "map": map_loss,
        }
        if joint and self.teacher is not None:
            losses.update(self.teacher(scene, plan, batch, self.visual.encoder))
        losses["total"] = sum(self.weights[name] * loss for name, loss in losses.items())
        return losses
