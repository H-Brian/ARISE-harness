"""Look at the bread again from above with the hand's own wrist camera and re-centre the grasp.

The head camera sees the table from one corner: near its image edge (x > 0.22 m
on the robot's side) a bread is cut off and its centre comes out up to 3 cm
short, and everywhere the camera-facing sides pull the estimate a few
millimetres toward the camera. From the look pose straight above the bread the
wrist camera of the arm that will grasp sees the whole bread from close by.

Points between ``min_height_m`` above the table and just over the bread's top
(the open fingers hang well above that from the look pose) are rasterised onto
a top-down grid; the connected blob nearest the first estimate is the bread.
Its centre is the centre of its top surface, its yaw and width come from the
tightest rectangle around its footprint. Points inside the basket's region (from the head camera's pass) are
dropped first, so a bread standing next to the basket does not merge with it.
When the wrist camera sees too little of it the head-camera estimate is kept.
"""

from __future__ import annotations

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.ndimage import binary_dilation, label

logger = logging.getLogger(__name__)
TABLE_Z = 0.74


class Output(TypedDict):
    target_x: float
    target_y: float
    target_yaw: float
    target_height: float
    target_width: float
    refined: bool
    shift_m: float


def _camera(observation: dict[str, Any], name: str) -> dict[str, Any] | None:
    cams = (observation or {}).get("cameras") or []
    if isinstance(cams, dict):
        cams = list(cams.values())
    return next((c for c in cams if c.get("name") == name), None)


def _world_points(cam: dict[str, Any]) -> np.ndarray:
    depth = np.asarray(cam["depth"], dtype=np.float64)
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0)
    z = depth[valid]
    pc = np.stack([(us[valid] - k[0, 2]) * z / k[0, 0], (vs[valid] - k[1, 2]) * z / k[1, 1], z], axis=-1)
    m = np.asarray(cam["pose_mat"], dtype=np.float64)
    return pc @ m[:3, :3].T + m[:3, 3]


def _footprint(xy: np.ndarray) -> tuple[float, float, float]:
    c = xy.mean(axis=0)
    cov = np.cov((xy - c).T) if len(xy) > 2 else np.eye(2)
    _, vecs = np.linalg.eigh(cov)
    major = vecs[:, 1]
    minor = np.array([-major[1], major[0]])
    a = (xy - c) @ major
    b = (xy - c) @ minor
    return (float(np.arctan2(major[1], major[0])), float(np.ptp(np.percentile(a, [2, 98]))),
            float(np.ptp(np.percentile(b, [2, 98]))))


def _box_footprint(xy: np.ndarray) -> tuple[float, float, float, np.ndarray]:
    """Long-axis yaw (rad), length, width and centre of the tightest rectangle around a footprint.

    The breads are boxes and loaves: a near-square slice has no principal axis, and a PCA heading
    there is as likely to lie along its diagonal as along an edge - closing the jaws across a
    diagonal holds the bread by two corners, and it only lets go at full opening, violently. So the
    heading is the one (in 2 degree steps over a quarter turn) whose 2-98 % extents enclose the
    smallest area.
    """
    c = xy.mean(axis=0)
    d = xy - c
    best = None
    for th in np.radians(np.arange(0.0, 90.0, 2.0)):
        u = np.array([np.cos(th), np.sin(th)])
        v = np.array([-u[1], u[0]])
        a_lo, a_hi = np.percentile(d @ u, [2, 98])
        b_lo, b_hi = np.percentile(d @ v, [2, 98])
        area = (a_hi - a_lo) * (b_hi - b_lo)
        if best is None or area < best[0]:
            best = (area, u, v, a_lo, a_hi, b_lo, b_hi)
    _, u, v, a_lo, a_hi, b_lo, b_hi = best
    mid = c + u * 0.5 * (a_lo + a_hi) + v * 0.5 * (b_lo + b_hi)
    la, lb = a_hi - a_lo, b_hi - b_lo
    if lb > la:
        u, la, lb = v, lb, la
    return float(np.arctan2(u[1], u[0])), float(la), float(lb), mid


def run(ctx: NodeContext, arm_id: int, target_x: float, target_y: float, target_yaw: float,
        target_height: float, target_width: float = 0.0, search_radius_m: float = 0.08,
        min_height_m: float = 0.008, cell_m: float = 0.004, min_points: int = 150,
        top_band_m: float = 0.010, max_shift_m: float = 0.05, basket_x: float = 0.0,
        basket_y: float = -0.2, basket_half_a: float = 0.0, basket_half_b: float = 0.0,
        basket_region_yaw: float = 0.0) -> Output:
    keep_head = {"target_x": float(target_x), "target_y": float(target_y), "target_yaw": float(target_yaw),
                 "target_height": float(target_height), "target_width": float(target_width),
                 "refined": False, "shift_m": 0.0}
    obs = ctx.tool("robot.get_observation")
    cam = _camera(obs, "left_camera" if int(arm_id) == 0 else "right_camera")
    if cam is None:
        logger.warning("no wrist camera frame; keeping the head-camera estimate")
        return keep_head
    p = _world_points(cam)
    hgt = p[:, 2] - TABLE_Z
    est = np.array([target_x, target_y])
    sel = (hgt >= min_height_m) & (hgt <= float(target_height) + 0.03) & \
          (np.hypot(p[:, 0] - est[0], p[:, 1] - est[1]) <= search_radius_m)
    if basket_half_a > 0 and basket_half_b > 0:
        u = np.array([np.cos(basket_region_yaw), np.sin(basket_region_yaw)])
        d = p[:, :2] - np.array([basket_x, basket_y])
        sel &= ~((np.abs(d @ u) <= basket_half_a) & (np.abs(d @ np.array([-u[1], u[0]])) <= basket_half_b))
    p, hgt = p[sel], hgt[sel]
    if len(p) < min_points:
        logger.warning("wrist camera sees only %d points near the bread; keeping the head-camera estimate", len(p))
        return keep_head
    ix = ((p[:, 0] - est[0] + search_radius_m) / cell_m).astype(int)
    iy = ((p[:, 1] - est[1] + search_radius_m) / cell_m).astype(int)
    n = int(2 * search_radius_m / cell_m) + 2
    grid = np.zeros((n, n), dtype=bool)
    grid[ix, iy] = True
    labels, n_lab = label(binary_dilation(grid, iterations=1), structure=np.ones((3, 3), dtype=bool))
    lab = labels[ix, iy]
    best, best_d = None, np.inf
    for k in range(1, n_lab + 1):
        s = lab == k
        if s.sum() < min_points:
            continue
        d = float(np.linalg.norm(p[s, :2].mean(axis=0) - est))
        if d < best_d:
            best, best_d = s, d
    if best is None:
        logger.warning("no blob of %d+ points near the bread in the wrist camera; keeping the head-camera estimate",
                       min_points)
        return keep_head
    q, hq = p[best], hgt[best]
    top = float(np.percentile(hq, 98))
    upper = q[hq >= top - top_band_m]
    centre = upper[:, :2].mean(axis=0) if len(upper) >= 10 else q[:, :2].mean(axis=0)
    yaw, length, width, _ = _box_footprint(q[:, :2])
    shift = float(np.linalg.norm(centre - est))
    data = {"head": [float(target_x), float(target_y)], "wrist": centre.tolist(), "shift_m": shift,
            "n_points": int(best.sum()), "top_m": top, "length_m": length, "width_m": width,
            "yaw_deg": float(np.degrees(yaw)), "head_yaw_deg": float(np.degrees(target_yaw))}
    if shift > max_shift_m:
        logger.warning("wrist estimate %.3f m from the head estimate; keeping the head-camera estimate", shift,
                       extra={"data": data})
        return keep_head
    logger.info("refine_target", extra={"data": data})
    return {"target_x": float(centre[0]), "target_y": float(centre[1]), "target_yaw": yaw,
            "target_height": max(top, 0.5 * float(target_height)), "target_width": width,
            "refined": True, "shift_m": shift}
