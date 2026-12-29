"""Locate the wine rack's upper slanted board and its low lip from one fixed camera's depth.

The rack's top tier is a grooved board tilted about the world x axis, falling toward +y and
ending at a low lip. Points in a work volume above the table are fitted with a trimmed plane;
the up-slope direction is the plane's steepest ascent; the lip is the lowest band of board
points along that direction; the board's x centre comes from its observed x extent (the near
end can be hidden by the cabinet, so the far edge plus the known half width is used when the
near edge is cut off). All geometry is camera-derived; nothing is read from the simulator.
"""

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation


class Output(TypedDict):
    route: str
    lip_point: dict
    up_slope: dict
    normal: dict
    x_axis: dict
    slope_deg: float
    x_min: float
    x_max: float
    x_center: float
    n_inliers: int
    residual_mm: float
    evidence: str


def _v3(a) -> dict:
    return {"x": float(a[0]), "y": float(a[1]), "z": float(a[2])}


def _world_points(cam: dict) -> np.ndarray:
    depth = np.asarray(cam["depth"], dtype=np.float64)
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0)
    z = np.where(valid, depth, 0.0)
    pc = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], axis=-1)
    rot, pos = cam["pose"]["rotation"], cam["pose"]["position"]
    r = Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]]).as_matrix()
    p = pc @ r.T + np.array([pos["x"], pos["y"], pos["z"]])
    return p[valid]


def run(
    ctx: NodeContext,
    observation: dict,
    camera_name: str = "agentview",
    table_z: float = -0.012,
    box_min: Any = (0.20, -0.46, 0.17),
    box_max: Any = (0.55, -0.12, 0.40),
    rack_half_width_m: float = 0.1344,
    inlier_m: float = 0.006,
) -> Output:
    cams = observation.get("cameras") or []
    cam = next((c for c in cams if c.get("name") == camera_name), None)
    if cam is None:
        raise RuntimeError(f"locate_rack_slot: no camera {camera_name!r}")
    p = _world_points(cam)
    lo = np.asarray(box_min, float) + np.array([0, 0, table_z])
    hi = np.asarray(box_max, float) + np.array([0, 0, table_z])
    p = p[np.all((p > lo) & (p < hi), axis=1)]
    if len(p) < 300:
        raise RuntimeError(f"locate_rack_slot: only {len(p)} depth points in the rack volume")
    # RANSAC over plane hypotheses whose normal tilts toward +y (board falls toward +y).
    rng = np.random.default_rng(0)
    best, best_n = None, -1
    for _ in range(300):
        s = p[rng.choice(len(p), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        if n[2] < 0:
            n = -n
        if not (0.6 < n[2] < 0.97 and n[1] > 0.2 and abs(n[0]) < 0.15):
            continue
        cnt = int((np.abs((p - s[0]) @ n) < inlier_m).sum())
        if cnt > best_n:
            best_n, best = cnt, (s[0], n)
    if best is None:
        raise RuntimeError("locate_rack_slot: no slanted board plane found")
    p0, n = best
    sel = np.abs((p - p0) @ n) < inlier_m
    for _ in range(5):
        q = p[sel]
        c = q.mean(axis=0)
        _, _, vt = np.linalg.svd(q - c, full_matrices=False)
        n = vt[2] if vt[2][2] > 0 else -vt[2]
        p0 = c
        sel = np.abs((p - p0) @ n) < inlier_m
    q = p[sel]
    resid = float(np.median(np.abs((q - p0) @ n)) * 1000)
    up = np.array([0.0, 0.0, 1.0])
    u = up - (up @ n) * n
    u /= np.linalg.norm(u)                       # steepest ascent along the board
    xa = np.cross(u, n)
    xa /= np.linalg.norm(xa)
    if xa[0] < 0:
        xa = -xa
    s = (q - p0) @ u
    s_lip = float(np.percentile(s, 0.5))
    band = q[s < s_lip + 0.01]
    x_min = float(np.percentile(q[:, 0], 0.5))
    x_max = float(np.percentile(q[:, 0], 99.5))
    if x_max - x_min > 2 * rack_half_width_m - 0.01:
        x_center = 0.5 * (x_min + x_max)
    else:
        x_center = x_min + rack_half_width_m
    lip = p0 + s_lip * u
    # put the lip point at the board centre in x (move along the board's x axis)
    lip = lip + ((x_center - lip[0]) / xa[0]) * xa
    slope = float(np.degrees(np.arccos(np.clip(n[2], -1, 1))))
    return {
        "route": "found", "lip_point": _v3(lip), "up_slope": _v3(u), "normal": _v3(n), "x_axis": _v3(xa),
        "slope_deg": slope, "x_min": x_min, "x_max": x_max, "x_center": float(x_center),
        "n_inliers": int(sel.sum()), "residual_mm": resid,
        "evidence": (f"board plane {int(sel.sum())} pts, slope {slope:.1f} deg, lip at "
                     f"({lip[0]:.3f},{lip[1]:.3f},{lip[2]:.3f}), x {x_min:.3f}..{x_max:.3f}, band {len(band)}"),
    }
