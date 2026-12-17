"""DriveLM graph QA and cached offline augmentation."""

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

CATEGORIES = ("perception", "prediction", "planning", "behavior")


def behavior_qa(xy, valid, speed=None):
    positions = np.asarray(xy)[valid]
    if not len(positions):
        return None
    end = positions[-1]
    if speed is None:
        speed = float(np.linalg.norm(end) / ((np.flatnonzero(valid)[-1] + 1) * 0.5))
    motion = "turn left" if end[1] >= 2 else "turn right" if end[1] <= -2 else "go straight"
    pace = "stopped" if speed < 0.5 else "slow" if speed < 5 else "moving"
    if np.linalg.norm(end) < 0.75 and pace == "stopped":
        motion = "remain stopped"
    return "What will the ego vehicle do?", f"It will {motion}. Its current motion is {pace}."


class DriveLM:
    def __init__(self, annotation=None, augmentations=None, seed=0):
        self.pairs = defaultdict(lambda: defaultdict(list))
        self.seed = seed
        if annotation:
            try:
                scenes = json.loads(Path(annotation).read_text(encoding="utf-8"))
            except FileNotFoundError as exc:
                raise FileNotFoundError(
                    f"DriveLM annotations are missing at {annotation}. "
                    "Provide the annotation file or set data.drivelm to null to use fallback QA."
                ) from exc
            for scene in scenes.values():
                for sample, frame in scene["key_frames"].items():
                    for category in CATEGORIES:
                        for pair in frame.get("QA", {}).get(category, ()):
                            self._add(sample, category, pair.get("Q"), pair.get("A"))
        if augmentations:
            with Path(augmentations).open(encoding="utf-8") as lines:
                for number, line in enumerate(lines, 1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                        if not self._add(row["sample_token"], row["category"], row["question"], row["answer"]):
                            raise ValueError("expected a supported category and nonempty text")
                    except (ValueError, KeyError, TypeError) as exc:
                        raise ValueError(f"{augmentations}:{number}: invalid augmentation: {exc}") from exc
        self.pairs = {sample: dict(categories) for sample, categories in self.pairs.items()}

    def _add(self, sample, category, question, answer):
        if (category not in CATEGORIES or not isinstance(sample, str) or not sample
                or not all(isinstance(text, str) and text.strip() for text in (question, answer))):
            return False
        pair = question.strip(), answer.strip()
        if pair not in self.pairs[sample][category]:
            self.pairs[sample][category].append(pair)
        return True

    def select(self, token, epoch, xy, valid, speed=None):
        """Sample a category uniformly, then a pair, repeatably across workers."""
        seed = hashlib.blake2b(f"{self.seed}:{epoch}:{token}".encode(), digest_size=8).digest()
        randomizer = random.Random(seed)
        pairs = self.pairs.get(token, {})
        categories = [category for category in CATEGORIES if pairs.get(category)]
        if categories:
            category = randomizer.choice(categories)
            return category, randomizer.choice(pairs[category])
        return "behavior", behavior_qa(xy, valid, speed)
