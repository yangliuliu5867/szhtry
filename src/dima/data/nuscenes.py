"""nuScenes keyframe tables, camera histories and ego-frame supervision."""

import json
from bisect import bisect_right
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from .drivelm import DriveLM

CAMERAS = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT", "CAM_BACK",
           "CAM_BACK_LEFT", "CAM_BACK_RIGHT")
MINI_SCENES = {
    "train": ("scene-0061", "scene-0553", "scene-0655", "scene-0757",
              "scene-0796", "scene-1077", "scene-1094", "scene-1100"),
    "val": ("scene-0103", "scene-0916"),
}
HORIZON = 6


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def transform(record):
    """Rigid transform from a nuScenes translation and wxyz quaternion."""
    w, x, y, z = np.asarray(record["rotation"], dtype=np.float64) / np.linalg.norm(record["rotation"])
    result = np.eye(4)
    result[:3, :3] = (
        (1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)),
        (2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)),
        (2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)),
    )
    result[:3, 3] = record["translation"]
    return result


def yaw(matrix):
    return np.arctan2(matrix[1, 0], matrix[0, 0])


def read_manifest(path):
    if Path(path).suffix == ".json":
        contents = _read(path)
        return set(contents["sample_tokens"] if isinstance(contents, dict) else contents)
    return {line.strip() for line in Path(path).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")}


def _split_scenes(version, split, custom):
    if custom is not None:
        return set(_read(custom) if isinstance(custom, (str, Path)) else custom)
    if split == "all":
        return None
    group = "train" if split == "train" else "val"
    if version == "v1.0-mini":
        return set(MINI_SCENES[group])
    try:
        from nuscenes.utils.splits import create_splits_scenes
    except ImportError as exc:
        raise RuntimeError("Install DiMA with [nuscenes] for official trainval splits, "
                           "or supply data.split_scenes as a JSON list of scene names.") from exc
    return set(create_splits_scenes()[group])


class NuScenesDataset(Dataset):
    def __init__(self, root, *, version="v1.0-mini", split="full_val", history=3,
                 image_size=(360, 640), agents=32, include_ego_status=False, can_bus_root=None,
                 drivelm=None, manifest=None, split_scenes=None, with_future_images=False,
                 require_full_future=False, require_future_cameras=False, check_files=True, route_from_future=False,
                 turning_threshold=2.0, seed=0):
        if version not in {"v1.0-mini", "v1.0-trainval"}:
            raise ValueError(f"Unsupported nuScenes release: {version}")
        if split not in {"all", "train", "full_val", "turning_targeted", "long_tail"}:
            raise ValueError(f"Unknown nuScenes split: {split}")
        if split == "long_tail" and manifest is None:
            raise ValueError("long_tail requires a sample-token manifest")
        if history < 1 or agents < 1 or turning_threshold <= 0:
            raise ValueError("Expected positive history, agent count and turning threshold")
        self.root, self.history, self.agents = Path(root), history, agents
        self.image_size = (image_size, image_size) if isinstance(image_size, int) else tuple(image_size)
        if len(self.image_size) != 2 or min(self.image_size) < 1:
            raise ValueError("image_size must be a positive [height, width]")
        self.version, self.split, self.with_future_images = version, split, with_future_images
        self.include_ego_status = include_ego_status
        self.route_from_future = route_from_future
        self.can_root = Path(can_bus_root or root)
        if (self.can_root / "can_bus").is_dir():
            self.can_root /= "can_bus"
        self.drivelm = drivelm if drivelm is not None else DriveLM(seed=seed)
        self.epoch = 0
        table_root = self.root / version
        scene_names = _split_scenes(version, split, split_scenes)
        scenes = [scene for scene in _read(table_root / "scene.json")
                  if scene_names is None or scene["name"] in scene_names or scene["token"] in scene_names]
        selected = {scene["token"] for scene in scenes}
        samples = [row for row in _read(table_root / "sample.json") if row["scene_token"] in selected]
        self.samples = {row["token"]: row for row in samples}
        sensor = {row["token"]: row["channel"] for row in _read(table_root / "sensor.json")}
        self.calibrations = {row["token"]: row for row in _read(table_root / "calibrated_sensor.json")}
        channels = {token: sensor[row["sensor_token"]] for token, row in self.calibrations.items()}
        self.sensors = defaultdict(dict)
        for row in _read(table_root / "sample_data.json"):
            channel = channels[row["calibrated_sensor_token"]]
            if row["sample_token"] in self.samples and row["is_key_frame"] and channel in (*CAMERAS, "LIDAR_TOP"):
                self.sensors[row["sample_token"]][channel] = row
        poses = {row["ego_pose_token"] for frame in self.sensors.values() for row in frame.values()}
        self.poses = {row["token"]: row for row in _read(table_root / "ego_pose.json") if row["token"] in poses}
        categories = {row["token"]: row["name"] for row in _read(table_root / "category.json")}
        self.categories = {row["token"]: categories[row["category_token"]]
                           for row in _read(table_root / "instance.json")}
        self.annotations = defaultdict(dict)
        self.annotation_tokens = {}
        for row in _read(table_root / "sample_annotation.json"):
            if row["sample_token"] in self.samples:
                self.annotations[row["sample_token"]][row["instance_token"]] = row
                self.annotation_tokens[row["token"]] = row
        self.scene_names = {scene["token"]: scene["name"] for scene in scenes}

        wanted = None if manifest is None else read_manifest(manifest)
        self.frames = []
        by_scene = defaultdict(list)
        for row in samples:
            by_scene[row["scene_token"]].append(row)
        cameras_ok = {
            token for token, frame in self.sensors.items()
            if "LIDAR_TOP" in frame and all(camera in frame and (
                not check_files or (self.root / frame[camera]["filename"]).is_file()) for camera in CAMERAS)
        }
        self.cameras_ok = cameras_ok
        for scene in scenes:
            timeline = sorted(by_scene[scene["token"]], key=lambda row: row["timestamp"])
            for index, row in enumerate(timeline):
                token = row["token"]
                if token not in cameras_ok or (wanted is not None and token not in wanted):
                    continue
                history_tokens = self._history(token, cameras_ok)
                future = self._future(row)
                if (require_full_future and not all(future)) or (
                    (with_future_images or require_future_cameras)
                    and any(item not in cameras_ok for item in future[:2])
                ):
                    continue
                if split == "turning_targeted":
                    ego, _ = self._ego_future(token, future)
                    if not all(future) or abs(ego[-1, 1]) < turning_threshold:
                        continue
                self.frames.append((token, history_tokens, future, index == 0))

    def __len__(self):
        return len(self.frames)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def _history(self, token, available):
        history = [token]
        for _ in range(self.history - 1):
            previous = self.samples[history[-1]]["prev"]
            history.append(previous if previous in available else history[-1])
        return tuple(reversed(history))

    def _future(self, row):
        future = [None] * HORIZON
        current = row
        while current["next"] in self.samples:
            current = self.samples[current["next"]]
            delta = current["timestamp"] - row["timestamp"]
            index = round(delta / 500_000) - 1
            if index >= HORIZON:
                break
            token = current["token"]
            if 0 <= index < HORIZON and abs(delta - (index + 1) * 500_000) <= 150_000:
                if "LIDAR_TOP" in self.sensors[token]:
                    future[index] = token
        return tuple(future)

    def _lidar(self, token):
        row = self.sensors[token]["LIDAR_TOP"]
        return self.poses[row["ego_pose_token"]], self.calibrations[row["calibrated_sensor_token"]]

    def _ego_future(self, token, future):
        inverse = np.linalg.inv(transform(self._lidar(token)[0]))
        matrices = [inverse @ transform(self._lidar(item)[0]) if item else np.eye(4) for item in future]
        xy = np.array([matrix[:2, 3] for matrix in matrices], dtype=np.float32)
        angles = np.array([yaw(matrix) for matrix in matrices], dtype=np.float32)
        return xy, angles

    def _vad_future(self, token, future):
        pose, calibration = self._lidar(token)
        world_to_lidar = np.linalg.inv(transform(pose) @ transform(calibration))
        offsets = np.zeros((HORIZON, 2), dtype=np.float32)
        previous = np.zeros(2)
        for index, item in enumerate(future):
            if item:
                pose, calibration = self._lidar(item)
                point = (world_to_lidar @ transform(pose) @ transform(calibration))[:2, 3]
                offsets[index] = point - previous
                previous = point
        return offsets

    @lru_cache(maxsize=64)
    def _can_messages(self, name):
        path = self.can_root / f"{name}_pose.json"
        rows = sorted(_read(path), key=lambda row: row["utime"]) if path.is_file() else []
        return [row["utime"] for row in rows], rows

    def _status(self, token):
        if not self.include_ego_status:
            return None
        sample = self.samples[token]
        times, rows = self._can_messages(self.scene_names[sample["scene_token"]])
        index = bisect_right(times, sample["timestamp"]) - 1
        if index >= 0 and sample["timestamp"] - times[index] <= 500_000:
            row = rows[index]
            return {"source": "can_bus", "timestamp": times[index],
                    "velocity": row["vel"], "acceleration": row["accel"],
                    "rotation_rate": row["rotation_rate"]}
        return None

    def _window(self, tokens):
        images, frames = [], []
        height, width = self.image_size
        for token in tokens:
            pose, lidar = self._lidar(token)
            ego_to_world = transform(pose)
            lidar_to_ego = transform(lidar)
            lidar_to_world = ego_to_world @ lidar_to_ego
            intrinsics, extrinsics, projections, views = [], [], [], []
            for camera in CAMERAS:
                row = self.sensors[token][camera]
                calibration = self.calibrations[row["calibrated_sensor_token"]]
                camera_to_ego = transform(calibration)
                camera_to_world = transform(self.poses[row["ego_pose_token"]]) @ camera_to_ego
                with Image.open(self.root / row["filename"]) as image:
                    scale = np.diag([width / image.width, height / image.height, 1])
                    rgb = image.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
                    views.append(np.array(rgb).transpose(2, 0, 1))
                intrinsic = scale @ np.array(calibration["camera_intrinsic"])
                intrinsics.append(intrinsic)
                extrinsics.append(camera_to_ego)
                project = np.eye(4)
                project[:3, :3] = intrinsic
                projections.append(project @ np.linalg.inv(camera_to_world) @ lidar_to_world)
            images.append(views)
            frames.append({
                "sample_token": token, "timestamp": self.samples[token]["timestamp"],
                "camera_intrinsics": np.asarray(intrinsics, dtype=np.float32),
                "camera_to_ego": np.asarray(extrinsics, dtype=np.float32),
                "lidar2img": np.asarray(projections, dtype=np.float32),
                "ego_to_world": ego_to_world, "ego_rotation": pose["rotation"],
                "lidar_to_ego": lidar_to_ego, "ego_status": self._status(token),
            })
        return np.asarray(images), frames

    def _velocity(self, row, inverse):
        previous = self.annotation_tokens.get(row["prev"])
        following = self.annotation_tokens.get(row["next"])
        a, b = previous or row, following or row
        seconds = (self.samples[b["sample_token"]]["timestamp"]
                   - self.samples[a["sample_token"]]["timestamp"]) / 1e6
        if not 0 < seconds <= (3.0 if previous and following else 1.5):
            return np.full(3, np.nan, dtype=np.float32)
        delta = np.subtract(b["translation"], a["translation"])
        return (inverse[:3, :3] @ delta / seconds).astype(np.float32)

    def _objects(self, token, inverse):
        objects = []
        for instance, row in self.annotations[token].items():
            pose = inverse @ transform(row)
            width, length, height = row["size"]
            category = self.categories[instance]
            objects.append({
                "instance_token": instance, "category": category,
                "type": 0 if category.startswith("vehicle.") else
                1 if category.startswith("human.pedestrian.") else -1,
                "box": np.array([*pose[:3, 3], length, width, height, yaw(pose)], dtype=np.float32),
                "velocity": self._velocity(row, inverse),
                "num_points": row.get("num_lidar_pts", 0) + row.get("num_radar_pts", 0),
            })
        return objects

    def __getitem__(self, index):
        token, history, future, start = self.frames[index]
        images, frames = self._window(history)
        xy, headings = self._ego_future(token, future)
        valid = np.array([bool(item) for item in future])
        inverse = np.linalg.inv(frames[-1]["ego_to_world"])
        objects = self._objects(token, inverse)
        future_objects = [self._objects(item, inverse) if item else [] for item in future]
        agent_rows = sorted((row for row in objects if row["type"] >= 0 and row["num_points"] > 0),
                            key=lambda row: np.linalg.norm(row["box"][:2]))[:self.agents]
        agents = np.zeros((self.agents, HORIZON, 2), dtype=np.float32)
        agent_valid = np.zeros((self.agents, HORIZON), dtype=bool)
        centers = np.zeros((self.agents, 2), dtype=np.float32)
        obstacle_count = max(map(len, future_objects))
        obstacles = np.zeros((HORIZON, obstacle_count, 5), dtype=np.float32)
        obstacle_types = np.full((HORIZON, obstacle_count), -1, dtype=np.int64)
        for i, row in enumerate(agent_rows):
            centers[i] = row["box"][:2]
        slots = {row["instance_token"]: i for i, row in enumerate(agent_rows)}
        for step, rows in enumerate(future_objects):
            for column, row in enumerate(rows):
                obstacles[step, column] = row["box"][[0, 1, 3, 4, 6]]
                obstacle_types[step, column] = row["type"]
                i = slots.get(row["instance_token"])
                if i is not None:
                    agents[i, step] = row["box"][:2]
                    agent_valid[i, step] = True
        status = frames[-1]["ego_status"]
        speed = float(np.linalg.norm(status["velocity"][:2])) if status else None
        category, pair = self.drivelm.select(token, self.epoch, xy, valid, speed)
        metadata = {"frames": frames, "scene_token": self.samples[token]["scene_token"], "sample_token": token}
        vad_offsets = self._vad_future(token, future)
        if self.route_from_future:
            end = vad_offsets.sum(axis=0)[0]
            metadata["command"] = 0 if end >= 2 else 1 if end <= -2 else 2
        result = {
            "images": images, "metadata": metadata, "ego_frame_xy": xy, "ego_valid": valid,
            "agents": agents, "agent_valid": agent_valid, "agent_centers": centers,
            "objects": objects, "ego_status": status, "qa": pair, "qa_category": category,
            "evaluation": {"sample_token": token, "sequence_start": start, "obstacles": obstacles,
                           "obstacle_valid": obstacle_types >= 0, "obstacle_types": obstacle_types,
                           "target_yaw": headings, "vad_lidar_offsets": vad_offsets},
        }
        if self.with_future_images:
            windows = [self._window(self._history(item, self.cameras_ok)) for item in future[:2]]
            result["future_images"] = np.stack([window[0] for window in windows])
            result["future_metadata"] = tuple({"frames": window[1], "sample_token": item}
                                              for window, item in zip(windows, future))
        return result
