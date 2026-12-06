import numpy as np
import pytest

from dima.eval.metrics import Grid, absolute_xy, box_cells, evaluate, trajectory_yaw


def empty(batch):
    return np.empty((batch, 6, 0, 5))


def test_metric_time_average_and_frame_masks():
    target = np.zeros((3, 6, 2))
    pred = target.copy()
    pred[0, :, 0] = np.arange(1, 7)
    pred[1, :, 0] = 10
    pred[2, :, 0] = 99
    valid = np.ones((3, 6), dtype=bool)
    valid[1, -1] = False
    valid[2, -1] = False
    pred[~valid] = np.nan
    start = [False, False, True]
    vad = evaluate(pred, target, empty(3), protocol="vad", valid=valid, sequence_start=start)
    std = evaluate(pred, target, empty(3), protocol="standardized", valid=valid, sequence_start=start)
    assert [vad[key]["l2_m"] for key in ("1s", "2s", "3s")] == [1.5, 2.5, 3.5]
    assert [std[key]["l2_m"] for key in ("1s", "2s", "3s")] == [6, 7, 3]
    assert std["all_steps"]["l2_m"] == pytest.approx(71 / 12)
    assert std["3s"]["l2_count"] == 2
    assert evaluate(pred[:1], target[:1], empty(1), protocol="standardized",
                    sequence_start=[True])["3s"]["l2_m"] is None


def test_grid_collision_filter_gt_overlap_and_horizon():
    pred = np.zeros((2, 6, 2))
    target = pred.copy()
    pred[..., 0] = 10
    boxes = np.broadcast_to([10, 0, 2, 2, 0], (2, 6, 1, 5)).copy()
    boxes[1, 1, 0] = [0, 0, 2, 2, 0]
    active = np.ones((2, 6, 1), dtype=bool)
    active[:, 0] = False
    for protocol, expected, count in (("vad", 25, 4), ("standardized", 100, 1)):
        metrics = evaluate(pred, target, boxes, protocol=protocol, obstacle_valid=active,
                           obstacle_types=np.array([[1], [0]]))
        assert metrics["1s"]["collision_pct"] == expected
        assert metrics["1s"]["collision_count"] == count
        assert metrics["2s"]["collision_pct"] == (62.5 if protocol == "vad" else 100)
    filtered = evaluate(pred, target, boxes, protocol="standardized", obstacle_types=np.ones((2, 1)) * 2)
    assert filtered["1s"]["collision_pct"] == 0


def test_orientation_changes_grid_collision_and_coordinates():
    pred = np.zeros((1, 6, 2))
    pred[..., 0] = 10
    target = np.zeros_like(pred)
    boxes = np.broadcast_to([10, 1.7, 0.6, 0.6, 0], (1, 6, 1, 5))
    straight = evaluate(pred, target, boxes, protocol="standardized")
    turned = evaluate(pred, target, boxes, protocol="standardized", pred_yaw=np.full((1, 6), np.pi / 2))
    assert straight["3s"]["collision_pct"] == 0
    assert turned["3s"]["collision_pct"] == 100
    assert not len(box_cells([100, 100, 2, 2, 0], Grid(0.1)))
    xy = absolute_xy([[1, 2], [3, 4]], offsets=True, frame="right_forward")
    np.testing.assert_array_equal(xy, [[2, -1], [6, -4]])
    yaw = trajectory_yaw(np.array([[[0, 1], [0, 2], [0, 2]]]))
    np.testing.assert_allclose(yaw, np.pi / 2)
