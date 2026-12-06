"""Cold-start planning from a joint checkpoint without constructing any teacher."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..synthetic import synthetic_batch
from ..vision import VisualPlanner
from .metrics import evaluate, trajectory_yaw


def load_visual_checkpoint(path, device="cpu"):
    # Lazy CPU mapping leaves teacher tensor storage unread during visual cold start.
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if payload["format"] != 1:
        raise ValueError(f"Unsupported checkpoint format: {payload['format']}")
    visual = VisualPlanner(payload["vision_config"])
    visual.load_state_dict(payload["visual"], strict=True)
    return visual.to(device).eval(), payload["vision_config"]


@torch.inference_mode()
def predict(visual, images, *, metadata=None):
    return visual(images, metadata=metadata)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run vision-only inference from a joint checkpoint")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--images", type=Path, help="Optional saved [B,T,V,3,H,W] image tensor")
    args = parser.parse_args(argv)
    if args.device == "cpu":
        torch.set_num_threads(1)
    visual, config = load_visual_checkpoint(args.checkpoint, args.device)
    if args.images:
        images = torch.load(args.images, map_location=args.device, weights_only=True)
        print(json.dumps({"device": args.device, "teacher_loaded": False,
                          "waypoints_xy_m": predict(visual, images).cpu().tolist()}, indent=2))
        return
    batch = synthetic_batch(config, batch=4, seed=71, device=args.device)
    prediction = predict(visual, batch.images).cpu().numpy()
    target = batch.ego.cpu().numpy()
    actors = batch.agents.cpu().numpy()
    sizes = np.broadcast_to([4.1, 1.8], actors.shape)
    yaw = trajectory_yaw((actors - actors[:, :, :1]).reshape(-1, config["waypoints"], 2))
    boxes = np.concatenate((actors, sizes, yaw.reshape(*actors.shape[:-1], 1)), axis=-1)
    boxes = boxes.transpose(0, 2, 1, 3)
    metrics = {
        protocol: evaluate(prediction, target, boxes, protocol=protocol,
                           valid=batch.ego_valid.cpu().numpy(),
                           obstacle_valid=batch.agent_valid.cpu().numpy().transpose(0, 2, 1))
        for protocol in ("standardized", "vad")
    }
    print(json.dumps({"device": args.device, "shape": list(prediction.shape),
                      "teacher_loaded": False, "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
