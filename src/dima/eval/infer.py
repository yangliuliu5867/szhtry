"""Cold-start planning from a joint checkpoint without constructing any teacher."""

import argparse
import json
from pathlib import Path

import torch

from ..config import load_config
from ..vision import VisualPlanner
from .dataset import evaluate_visual


def load_visual_checkpoint(path, device="cpu", *, full_config=False):
    # Lazy CPU mapping leaves teacher tensor storage unread during visual cold start.
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if payload["format"] != 1:
        raise ValueError(f"Unsupported checkpoint format: {payload['format']}")
    visual = VisualPlanner(payload["vision_config"])
    visual.load_state_dict(payload["visual"], strict=True)
    return visual.to(device).eval(), payload["config"] if full_config else payload["vision_config"]


@torch.inference_mode()
def predict(visual, images, *, metadata=None):
    return visual(images, metadata=metadata)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run vision-only inference from a joint checkpoint")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--images", type=Path, help="Optional saved [B,T,V,3,H,W] image tensor")
    parser.add_argument("--config", type=Path, help="Override dataset and evaluation settings")
    parser.add_argument("--max-samples", type=int)
    args = parser.parse_args(argv)
    if args.device == "cpu":
        torch.set_num_threads(1)
    visual, config = load_visual_checkpoint(args.checkpoint, args.device, full_config=True)
    if args.config:
        override = load_config(args.config)
        config.update(data=override.get("data", {}), train=override["train"])
    if args.images:
        images = torch.load(args.images, map_location=args.device, weights_only=True)
        print(json.dumps({"device": args.device, "teacher_loaded": False,
                          "waypoints_xy_m": predict(visual, images).cpu().tolist()}, indent=2))
        return
    count, metrics = evaluate_visual(visual, config, device=args.device, max_samples=args.max_samples)
    print(json.dumps({"device": args.device, "shape": [count, config["vision"]["waypoints"], 2],
                      "teacher_loaded": False, "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
