import json
from collections import defaultdict

import numpy as np
import pytest
import torch
from PIL import Image

from dima.data import DatasetBatches, NuScenesDataset, collate_training, make_dataset
from dima.data.drivelm import CATEGORIES, DriveLM, behavior_qa
from dima.data.nuscenes import CAMERAS
from dima.eval.dataset import evaluate_visual
from dima.model import DiMA


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def mini(tmp_path):
    version = tmp_path / "v1.0-mini"
    version.mkdir()
    image_dir = tmp_path / "samples"
    image_dir.mkdir()
    can_dir = tmp_path / "can_bus"
    can_dir.mkdir()
    table = defaultdict(list)
    channels = (*CAMERAS, "LIDAR_TOP")
    for i, channel in enumerate(channels):
        table["sensor"].append({"token": channel, "channel": channel,
                                "modality": "camera" if i < 6 else "lidar"})
        table["calibrated_sensor"].append({
            "token": f"cal-{channel}", "sensor_token": channel, "translation": [0, 0, 1],
            "rotation": [1, 0, 0, 0] if i < 6 else [np.sqrt(.5), 0, 0, -np.sqrt(.5)],
            "camera_intrinsic": [[20, 0, 4], [0, 20, 3], [0, 0, 1]],
        })
    table["category"].extend([{"token": "car", "name": "vehicle.car"},
                              {"token": "ped", "name": "human.pedestrian.adult"}])
    table["instance"].extend([{"token": "actor", "category_token": "car"},
                              {"token": "walker", "category_token": "ped"}])
    for scene, name in (("train", "scene-0061"), ("val", "scene-0103")):
        table["scene"].append({"token": scene, "name": name, "first_sample_token": f"{scene}0",
                               "last_sample_token": f"{scene}7", "nbr_samples": 8})
        for j in range(8):
            token = f"{scene}{j}"
            timestamp = 10_000_000 + j * 500_000
            table["sample"].append({"token": token, "scene_token": scene, "timestamp": timestamp,
                                    "prev": f"{scene}{j-1}" if j else "",
                                    "next": f"{scene}{j+1}" if j < 7 else ""})
            table["ego_pose"].append({"token": f"pose-{token}", "translation": [2 * j, j if scene == "val" else 0, 0],
                                      "rotation": [1, 0, 0, 0]})
            for i, channel in enumerate(channels):
                filename = f"samples/{token}-{channel}.jpg"
                if i < 6:
                    Image.new("RGB", (8, 6), (10 * j, 20 * i, 50)).save(tmp_path / filename)
                table["sample_data"].append({
                    "token": f"{token}-{channel}", "sample_token": token, "is_key_frame": True,
                    "filename": filename, "ego_pose_token": f"pose-{token}", "timestamp": timestamp,
                    "calibrated_sensor_token": f"cal-{channel}",
                })
            table["sample_annotation"].append({
                "token": f"{token}-car", "sample_token": token, "instance_token": "actor",
                "translation": [20 + j, 7, 0], "rotation": [np.sqrt(0.5), 0, 0, np.sqrt(0.5)],
                "size": [2, 4, 1.5], "num_lidar_pts": 10, "num_radar_pts": 2,
                "prev": f"{scene}{j-1}-car" if j else "", "next": f"{scene}{j+1}-car" if j < 7 else "",
            })
            if j == 3:
                table["sample_annotation"].append({
                    "token": f"{token}-ped", "sample_token": token, "instance_token": "walker",
                    "translation": [8, -10, 0], "rotation": [1, 0, 0, 0], "size": [.5, .5, 1.8],
                    "num_lidar_pts": 5, "prev": "", "next": "",
                })
        write(can_dir / f"{name}_pose.json", [
            {"utime": 10_000_000, "vel": [4, 0, 0], "accel": [1, 0, 0], "rotation_rate": [0, 0, 0.1]},
            {"utime": 10_500_001, "vel": [99, 0, 0], "accel": [0, 0, 0], "rotation_rate": [0, 0, 0]},
        ])
    for name, rows in table.items():
        write(version / f"{name}.json", rows)
    return tmp_path


def test_nuscenes_calibration_history_can_and_tracks(mini):
    dataset = NuScenesDataset(mini, history=2, image_size=(3, 4), agents=3,
                             include_ego_status=True, with_future_images=True)
    assert len(dataset) == 6
    row = dataset[1]
    assert row["metadata"]["sample_token"] == "val1"
    assert row["images"].shape == (2, 6, 3, 3, 4)
    assert row["images"].dtype == np.uint8
    assert (row["images"][0, 0] != row["images"][1, 0]).any()
    assert [frame["sample_token"] for frame in row["metadata"]["frames"]] == ["val0", "val1"]
    frame = row["metadata"]["frames"][1]
    np.testing.assert_allclose(frame["camera_intrinsics"][0], [[10, 0, 2], [0, 10, 1.5], [0, 0, 1]])
    np.testing.assert_allclose(frame["lidar2img"][0, :3, :3],
                               frame["camera_intrinsics"][0] @ frame["lidar_to_ego"][:3, :3], atol=1e-6)
    np.testing.assert_allclose(frame["camera_to_ego"][0, :3, 3], [0, 0, 1])
    np.testing.assert_allclose(row["ego_frame_xy"], [[2 * i, i] for i in range(1, 7)])
    assert row["ego_valid"].all()
    assert row["ego_status"]["velocity"][0] == 4  # Nearest causal CAN message.
    assert row["qa_category"] == "behavior" and "turn left" in row["qa"][1]
    actor = row["objects"][0]
    np.testing.assert_allclose(actor["box"], [19, 6, 0, 4, 2, 1.5, np.pi / 2])
    np.testing.assert_allclose(actor["velocity"], [2, 0, 0])
    assert row["agent_valid"].sum() == 6
    assert row["evaluation"]["obstacle_types"][1].tolist() == [0, 1]
    np.testing.assert_allclose(row["evaluation"]["vad_lidar_offsets"], [[-1, 2]] * 6, atol=1e-6)
    assert row["future_images"].shape == (2, 2, 6, 3, 3, 4)
    assert row["future_metadata"][1]["sample_token"] == "val3"
    assert dataset[0]["evaluation"]["sequence_start"]
    assert not row["evaluation"]["sequence_start"]


def test_splits_partial_windows_and_manifest(mini):
    manifest = mini / "tail.json"
    write(manifest, {"sample_tokens": ["val1", "val7", "train0"]})
    options = {"image_size": 4, "history": 2}
    tail = NuScenesDataset(mini, split="long_tail", manifest=manifest, **options)
    assert [row[0] for row in tail.frames] == ["val1", "val7"]
    assert not tail[1]["ego_valid"].any() and tail[1]["qa"] is None
    assert tail[0]["ego_status"] is None and "command" not in tail[0]["metadata"]
    turns = NuScenesDataset(mini, split="turning_targeted", route_from_future=True, **options)
    assert [row[0] for row in turns.frames] == ["val0", "val1"]
    assert turns[0]["metadata"]["command"] == 1
    (mini / "v1.0-mini").rename(mini / "v1.0-trainval")
    trainval = {"version": "v1.0-trainval", "split_scenes": ["scene-0061"], **options}
    (mini / "samples" / "train2-CAM_FRONT.jpg").unlink()
    train = NuScenesDataset(mini, split="train", **trainval)
    assert "train2" not in [row[0] for row in train.frames]
    row = train[2]
    assert [frame["sample_token"] for frame in row["metadata"]["frames"]] == ["train3", "train3"]
    with pytest.raises(ValueError, match="requires a sample-token manifest"):
        NuScenesDataset(mini, split="long_tail", **options)


def test_drivelm_selection_and_offline_jsonl(mini):
    annotation, cache = mini / "drivelm.json", mini / "offline.jsonl"
    write(annotation, {"val": {"key_frames": {"val1": {"QA": {
        key: [{"Q": f"{key}?", "A": "yes"}] for key in CATEGORIES
    }}}}})
    cache.write_text(json.dumps({"sample_token": "val1", "category": "perception",
                                 "question": "augmented?", "answer": "also yes"}) + "\n")
    qa = DriveLM(annotation, cache, seed=42)
    points, valid = np.zeros((6, 2)), np.ones(6, dtype=bool)
    draws = [qa.select("val1", epoch, points, valid) for epoch in range(80)]
    assert {pair[0] for pair in draws} == set(CATEGORIES)
    assert ("perception", ("augmented?", "also yes")) in draws
    assert qa.select("val1", 10, points, valid) == draws[10]
    assert qa.select("absent", 0, points, valid)[1] == behavior_qa(points, valid)
    cache.write_text(cache.read_text() + '{"category":"unknown"}\n')
    with pytest.raises(ValueError, match=r"offline.jsonl:2"):
        DriveLM(annotation, cache)


def test_real_data_collation_training_and_evaluation(mini, config):
    config["data"] = {"backend": "nuscenes", "root": str(mini), "version": "v1.0-mini"}
    dataset = make_dataset(config, training=True)
    assert len(dataset) == 2
    batches = DatasetBatches(dataset, config)
    batch = batches(2, 1, torch.device("cpu"))
    assert dataset.epoch == 1
    assert batch.future_images.shape[:4] == (2, 2, 2, 6)
    assert batch.ego_valid.all() and batch.edit_valid.all()
    assert batch.images.max() <= 1
    model = DiMA(config)
    result = model(batch)
    assert torch.isfinite(result["total"]) and result["map"] == 0
    result["total"].backward()
    count, metrics = evaluate_visual(model.visual, config, device="cpu", max_samples=3)
    assert count == 3
    assert metrics["standardized"]["3s"]["l2_count"] == 2
    assert metrics["vad"]["3s"]["l2_count"] == 12
    samples = [dataset[0], dataset[1]]
    assert collate_training(samples, config, "cpu").agent_centers.shape == (2, config["vision"]["agents"], 2)
