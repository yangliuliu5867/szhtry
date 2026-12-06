"""YAML configuration and cumulative DiMA ablations."""

from copy import deepcopy
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path("configs/vad_tiny_local.yaml")
ABLATIONS = ("baseline", "vqa", "kl", "recon", "future", "scene-edit")


def _merge(base, overrides):
    result = deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def _load(path, ancestors=()):
    path = path.resolve()
    if path in ancestors:
        raise ValueError(f"Circular config inheritance: {path}")
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    parent = config.pop("extends", None)
    return _merge(_load(path.parent / parent, (*ancestors, path)), config) if parent else config


def load_config(path=DEFAULT_CONFIG, ablation=None):
    config = _load(Path(path))
    if ablation is not None:
        index = ABLATIONS.index(ablation)
        tasks = ("vqa", "distill", "recon", "future", "scene_edit")
        config["ablation"] = {name: i < index for i, name in enumerate(tasks)}
    return config
