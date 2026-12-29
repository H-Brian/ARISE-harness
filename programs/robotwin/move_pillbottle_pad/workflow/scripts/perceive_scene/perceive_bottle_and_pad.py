"""Bottle axis and pad centre from the head camera's metric depth.

Runs after perceiving-objects-by-height's ``perceive_by_height`` has picked the
bottle as the largest blob standing above the table in the bottle's reset
region; this node turns that blob into the bottle's axis and size, and finds
the pad as the blue patch lying flat on the table. No detector, no prompt, no
simulator state.

Bottle axis: the head camera looks down at ~37 deg, so the cap's top face (the
top 5 mm of the blob) is seen from above; a circle is fitted through the face's
true rim (outline pixels not cut by the image border or an occluder), which
stays on the axis when the bottle stands at the edge of the view (x > ~0.22 m
at y < -0.05 m). The face's plain centroid is the fallback.

Pad centre: the pad is an 8 x 8 cm axis-aligned square. Each of its four edges
is taken from the blue pixels when the pixels just beyond that edge show bare
table; when they are out of the image, or hidden behind the bottle or an arm,
the opposite edge plus the known side length stands in for it.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.ndimage import binary_erosion, maximum_filter, minimum_filter
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)

TABLE_Z = 0.74
PAD_SIDE = 0.08


class Output(TypedDict):
    bottle_obb: dict
    pad_obb: dict
    arm_id: int
    table_z: float
    evidence: str


def _frame(obs: dict, name: str) -> dict | None:
    cams = obs.get("cameras") or []
    if isinstance(cams, dict):
        cams = list(cams.values())
    return next((c for c in cams if c.get("name") == name), None)


def _pose_mat(cam: dict) -> np.ndarray:
    if cam.get("pose_mat") is not None:
        return np.asarray(cam["pose_mat"], dtype=np.float64)
    p, r = cam["pose"]["position"], cam["pose"]["rotation"]
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix()
    m[:3, 3] = [p["x"], p["y"], p["z"]]
    return m


def _world(cam: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    depth = np.asarray(cam["depth"], dtype=np.float64)
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0)
    z = np.where(valid, depth, 0.0)
    pc = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], axis=-1)
    m = _pose_mat(cam)
    return pc @ m[:3, :3].T + m[:3, 3], valid, k, m


def _project(k: np.ndarray, m: np.ndarray, p: np.ndarray) -> tuple[float, float, float]:
    pc = (p - m[:3, 3]) @ m[:3, :3]
    return k[0, 0] * pc[0] / pc[2] + k[0, 2], k[1, 1] * pc[1] / pc[2] + k[1, 2], pc[2]


def _table_z(world: np.ndarray, valid: np.ndarray) -> float:
    """Median height of the points within 1.5 cm of the nominal table top."""
    z = world[..., 2][valid]
    near = z[np.abs(z - TABLE_Z) < 0.015]
    return float(np.median(near)) if near.size > 500 else TABLE_Z


def rim_circle(world: np.ndarray, valid: np.ndarray, face: np.ndarray, top: float,
               border_px: int = 3) -> tuple[float, float, float, int] | None:
    """Circle through the cap face's true rim: its outline pixels whose neighbourhood drops away below the
    face and holds nothing above it -- outline pixels cut by the image border or by an occluder are left out,
    so a cap seen only in part still gives an unbiased centre."""
    h, w = face.shape
    z = np.where(valid, world[..., 2], np.nan)
    outline = face & ~binary_erosion(face)
    inner = np.zeros_like(face)
    inner[border_px:h - border_px, border_px:w - border_px] = True
    z_lo = np.where(np.isnan(z), np.inf, z)
    z_hi = np.where(np.isnan(z), -np.inf, z)
    drops = minimum_filter(z_lo, size=5) < top - 0.01
    clear = maximum_filter(z_hi, size=5) < top + 0.01
    rim = outline & inner & drops & clear
    pts = world[rim][:, :2]
    if len(pts) < 12:
        return None
    a = np.c_[2.0 * pts, np.ones(len(pts))]
    sol = np.linalg.lstsq(a, (pts ** 2).sum(axis=1), rcond=None)[0]
    for _ in range(3):   # trim outline pixels far off the circle (a label edge, a stray pixel)
        rad = np.sqrt(max(sol[2] + sol[:2] @ sol[:2], 0.0))
        res = np.abs(np.hypot(pts[:, 0] - sol[0], pts[:, 1] - sol[1]) - rad)
        keep = res < max(0.002, 2.5 * np.median(res))
        if keep.sum() < 12:
            break
        pts = pts[keep]
        a = np.c_[2.0 * pts, np.ones(len(pts))]
        sol = np.linalg.lstsq(a, (pts ** 2).sum(axis=1), rcond=None)[0]
    rad = float(np.sqrt(max(sol[2] + sol[:2] @ sol[:2], 0.0)))
    return float(sol[0]), float(sol[1]), rad, len(pts)


def run(ctx: NodeContext, observation: dict, bottle_obb: dict, bottle_cloud: dict,
        camera_name: str = "head_camera") -> Output:
    cam = _frame(observation, camera_name)
    if cam is None:
        raise RuntimeError(f"no camera frame named {camera_name!r}")
    if not bottle_obb:
        raise RuntimeError("perceive_by_height found no standing object in the bottle's region")
    world, valid, k, m = _world(cam)
    table = _table_z(world, valid)
    height = np.where(valid, world[..., 2] - table, np.nan)
    rgb = np.asarray(cam["rgb"]).astype(np.int32)
    blue = valid & (rgb[..., 2] > 120) & (rgb[..., 0] < 90) & (rgb[..., 1] < 90) & (np.abs(height) < 0.012)
    h_img, w_img = height.shape

    # ---- bottle axis from the cap of the blob perceive_by_height chose
    pts = np.asarray(bottle_cloud["points"], dtype=np.float64)
    hts = pts[:, 2] - table
    top = float(np.percentile(hts, 98))
    cap = pts[hts > top - 0.005][:, :2]
    cx, cy = float(np.mean(cap[:, 0])), float(np.mean(cap[:, 1]))
    near = valid & (np.hypot(world[..., 0] - cx, world[..., 1] - cy) < 0.06)
    face = near & (height > top - 0.005) & (height < top + 0.01)
    fit = rim_circle(world, valid, face, table + top)
    rim_used = bool(fit is not None and 0.008 < fit[2] < 0.045 and np.hypot(fit[0] - cx, fit[1] - cy) < 0.03)
    if rim_used:
        cx, cy = fit[0], fit[1]
    diam = float(np.percentile(pts[:, 0], 98) - np.percentile(pts[:, 0], 2))
    r = 0.5 * diam
    bottle = {"center": {"x": cx, "y": cy, "z": table + 0.5 * top},
              "extent": {"x": r, "y": r, "z": 0.5 * top},
              "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0}}

    # ---- pad: blue patch, edges completed with the known side length
    if int(blue.sum()) < 20:
        raise RuntimeError(f"no blue pad in {camera_name}: {int(blue.sum())} blue table pixels")
    bp = world[blue]
    lo = np.percentile(bp[:, :2], 1, axis=0)
    hi = np.percentile(bp[:, :2], 99, axis=0)
    mid = 0.5 * (lo + hi)
    occluder = valid & (height > 0.012)

    def _true_edge(axis: int, value: float, sign: float) -> bool:
        """Pixels 1.5 cm beyond this edge show bare table (not out of view, not hidden)."""
        for frac in (-0.25, 0.0, 0.25):
            p = np.array([mid[0], mid[1], table + 0.002])
            p[axis] = value + sign * 0.015
            p[1 - axis] = mid[1 - axis] + frac * PAD_SIDE
            u, v, zc = _project(k, m, p)
            ui, vi = int(round(u)), int(round(v))
            if zc <= 0 or not (1 <= ui < w_img - 1 and 1 <= vi < h_img - 1):
                return False
            win = (slice(vi - 1, vi + 2), slice(ui - 1, ui + 2))
            if occluder[win].any() or not valid[win].all():
                return False
        return True

    center = mid.copy()
    edges = {}
    for axis in (0, 1):
        lo_ok, hi_ok = _true_edge(axis, lo[axis], -1.0), _true_edge(axis, hi[axis], +1.0)
        extent = hi[axis] - lo[axis]
        if extent > PAD_SIDE - 0.01 or (lo_ok and hi_ok):
            center[axis] = mid[axis]
        elif lo_ok:
            center[axis] = lo[axis] + 0.5 * PAD_SIDE
        elif hi_ok:
            center[axis] = hi[axis] - 0.5 * PAD_SIDE
        edges["xy"[axis]] = {"lo": round(float(lo[axis]), 4), "hi": round(float(hi[axis]), 4),
                             "lo_ok": lo_ok, "hi_ok": hi_ok}
    pad_top = float(np.median(bp[:, 2]))
    half_t = 0.5 * max(pad_top - table, 0.0)
    pad = {"center": {"x": float(center[0]), "y": float(center[1]), "z": pad_top - half_t},
           "extent": {"x": 0.5 * PAD_SIDE, "y": 0.5 * PAD_SIDE, "z": half_t},
           "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0}}
    arm_id = 1 if cx > 0 else 0
    ev = (f"bottle ({cx:.3f},{cy:.3f}) {'rim' if rim_used else 'centroid'} h={top * 100:.1f}cm d={diam * 100:.1f}cm; pad "
          f"({center[0]:.3f},{center[1]:.3f}) {int(blue.sum())}px edges {edges}; table {table:.4f}; arm {arm_id}")
    logger.info(ev)
    return {"bottle_obb": bottle, "pad_obb": pad, "arm_id": arm_id, "table_z": table, "evidence": ev}
