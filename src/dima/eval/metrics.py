"""Open-loop trajectory metrics in the current ego frame (x forward, y left)."""

from dataclasses import dataclass
from math import cos, pi, sin

import numpy as np

HORIZONS = (1, 2, 3)
EGO_LENGTH = 4.084
EGO_WIDTH = 1.85


@dataclass(frozen=True)
class Grid:
    resolution: float
    extent: float = 50.0

    @property
    def size(self):
        return int(round(2 * self.extent / self.resolution))


def absolute_xy(trajectory, *, offsets=False, frame="ego"):
    """Convert planar increments or image axes (right, forward) to ego xy."""
    xy = np.asarray(trajectory, dtype=np.float64)
    if offsets:
        xy = xy.cumsum(axis=-2)
    if frame == "right_forward":
        return np.stack((xy[..., 1], -xy[..., 0]), axis=-1)
    if frame != "ego":
        raise ValueError(f"Unknown coordinate frame: {frame}")
    return xy


def trajectory_yaw(xy, valid=None):
    """Estimate heading from displacements, starting at the ego origin."""
    heading = np.zeros(xy.shape[:-1], dtype=float)
    previous = np.zeros_like(xy[:, 0])
    for step in range(xy.shape[1]):
        point = xy[:, step]
        active = np.isfinite(point).all(axis=-1)
        if valid is not None:
            active &= valid[:, step]
        delta = np.where(active[:, None], point - previous, 0)
        has_motion = (np.linalg.norm(delta, axis=-1) > 1e-8) & active
        angle = np.arctan2(delta[:, 1], delta[:, 0])
        heading[:, step] = np.where(has_motion, angle, heading[:, step - 1] if step else 0)
        previous = np.where(active[:, None], point, previous)
    return heading


def box_cells(box, grid, *, vad=False):
    """Return flattened BEV raster cells covered by [x, y, length, width, yaw]."""
    x, y, length, width, yaw = box
    if vad:
        # VAD projects LiDAR x-right/y-forward points onto an OpenCV-style image.
        x, y, yaw = -y, x, yaw + pi / 2
    corners = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]], dtype=float)
    corners *= [length / 2, width / 2]
    c, s = cos(yaw), sin(yaw)
    corners = corners @ np.array([[c, s], [-s, c]]) + [x, y]
    # Column increases with x, row increases with -y in the selected frame.
    polygon = (corners * [1, -1] + grid.extent) / grid.resolution
    polygon = np.rint(polygon) if vad else polygon - 0.5
    lo = np.maximum(np.ceil(polygon.min(axis=0)).astype(int), 0)
    hi = np.minimum(np.floor(polygon.max(axis=0)).astype(int), grid.size - 1)
    cols, rows = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
    points = np.column_stack((cols.ravel(), rows.ravel()))
    edges = np.roll(polygon, -1, axis=0) - polygon
    delta = points[:, None] - polygon
    side = edges[:, 0] * delta[..., 1] - edges[:, 1] * delta[..., 0]
    inside = (side >= -1e-9).all(axis=1) | (side <= 1e-9).all(axis=1)
    return (rows.ravel() * grid.size + cols.ravel())[inside]


def _vad_ego_cells(xy, grid):
    # Released VAD rasterizes the fixed footprint once, translates the covered
    # indices in LiDAR coordinates, then truncates and clips the translated indices.
    start = -grid.extent + grid.resolution / 2
    longitudinal = (np.array([-EGO_LENGTH / 2, EGO_LENGTH / 2]) + 0.5 - start) / grid.resolution
    lateral = (np.array([-EGO_WIDTH / 2, EGO_WIDTH / 2]) - start) / grid.resolution
    x = np.arange(np.ceil(longitudinal[0]), np.floor(longitudinal[1]) + 1)
    y = np.arange(np.ceil(lateral[0]), np.floor(lateral[1]) + 1)
    cols, rows = np.meshgrid(y - xy[1] / grid.resolution,
                             grid.size - (x + xy[0] / grid.resolution))
    rows = rows.astype(int).clip(0, grid.size - 1)
    cols = cols.astype(int).clip(0, grid.size - 1)
    return (rows * grid.size + cols).ravel()


def _ego_cells(xy, yaw, grid, vad):
    if vad:
        return _vad_ego_cells(xy, grid)
    return box_cells([*xy, EGO_LENGTH, EGO_WIDTH, yaw], grid)


def _mean(values, included):
    return float(np.where(included, values, 0).sum() / included.sum()) if included.any() else None


def evaluate(pred, target, obstacles, *, protocol, valid=None, sequence_start=None,
             obstacle_valid=None, obstacle_types=None, pred_yaw=None, target_yaw=None,
             standardized_resolution=0.1):
    """Return 1/2/3 s L2/collision. Obstacles are [B,6,N,5] in ego-frame meters/radians.

    Type 0 means vehicle and type 1 pedestrian. Omitted types include all boxes.
    Positive sequence_start values mark first keyframes with missing temporal context.
    """
    vad = protocol == "vad"
    if not vad and protocol != "standardized":
        raise ValueError(f"Unknown evaluation protocol: {protocol}")
    pred, target, obstacles = map(np.asarray, (pred, target, obstacles))
    if (pred.ndim != 3 or pred.shape[1:] != (6, 2) or target.shape != pred.shape or
            obstacles.ndim != 4 or obstacles.shape[:2] != pred.shape[:2] or obstacles.shape[-1] != 5):
        raise ValueError("Expected trajectories [B,6,2] and obstacles [B,6,N,5]")
    shape = pred.shape[:2]
    valid = np.ones(shape, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    finite = np.isfinite(pred).all(axis=-1) & np.isfinite(target).all(axis=-1)
    if valid.shape != shape or not finite[valid].all():
        raise ValueError("Valid trajectory waypoints must be finite and use a [B,6] mask")
    starts = np.zeros(shape[0], dtype=bool) if sequence_start is None else np.asarray(sequence_start, dtype=bool)
    if starts.shape != (shape[0],):
        raise ValueError("Expected sequence_start [B]")
    clips = valid.all(axis=1) if vad else ~starts
    l2 = np.where(valid, np.linalg.norm(pred - target, axis=-1), 0)
    col = np.zeros(shape, dtype=bool)
    col_included = np.broadcast_to(clips[:, None], shape).copy()
    active = np.isfinite(obstacles).all(axis=-1) & (obstacles[..., 2:4] > 0).all(axis=-1)
    if obstacle_valid is not None:
        active &= np.asarray(obstacle_valid, dtype=bool)
    if obstacle_types is not None:
        types = np.asarray(obstacle_types)
        active &= np.isin(types[:, None, :] if types.ndim == 2 else types, (0, 1))
    grid = Grid(0.5 if vad else standardized_resolution)
    if grid.resolution <= 0:
        raise ValueError("BEV resolution must be positive")
    pred_yaw = (np.zeros(shape) if vad else trajectory_yaw(pred, valid) if pred_yaw is None
                else np.asarray(pred_yaw))
    target_yaw = (np.zeros(shape) if vad else trajectory_yaw(target, valid) if target_yaw is None
                  else np.asarray(target_yaw))
    for sample, step in zip(*np.where(clips[:, None] & valid)):
        occupied = set()
        for box in obstacles[sample, step, active[sample, step]]:
            occupied.update(box_cells(box, grid, vad=vad))
        if not occupied:
            continue
        gt_cells = _ego_cells(target[sample, step], target_yaw[sample, step], grid, vad)
        if not occupied.isdisjoint(gt_cells):
            # Released VAD suppresses these hits while retaining its sample denominator.
            if not vad:
                col_included[sample, step] = False
            continue
        cells = _ego_cells(pred[sample, step], pred_yaw[sample, step], grid, vad)
        col[sample, step] = not occupied.isdisjoint(cells)

    def metrics(selection):
        l2_mask = np.broadcast_to(clips[:, None], shape)[:, selection]
        return {"l2_m": _mean(l2[:, selection], l2_mask),
                "collision_pct": _mean(col[:, selection] * 100, col_included[:, selection]),
                "l2_count": int(l2_mask.sum()), "collision_count": int(col_included[:, selection].sum())}

    result = {f"{sec}s": metrics(slice(None, sec * 2) if vad else slice(sec * 2 - 1, sec * 2))
              for sec in HORIZONS}
    measured = list(result.values())
    result["avg"] = {
        key: float(np.mean(values)) if (values := [row[key] for row in measured if row[key] is not None]) else None
        for key in ("l2_m", "collision_pct")
    }
    if not vad:
        result["all_steps"] = metrics(slice(None))
    return result
