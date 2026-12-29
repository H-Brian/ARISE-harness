"""Locate the black bowl next to the ramekin and the plate from the agentview RGB-D frame.

Pure vision (no sim state): back-project metric depth through the calibrated camera pose
into the robot-base frame, then slice by height above the table:
  * bowl rims are the only round rims in z in (0.0335, 0.045) (bowl rim top ~0.0385,
    ramekin rim top ~0.030), circle fit r ~ 0.054;
  * the ramekin rim lives in z in (0.020, 0.031) away from bowls, circle fit r ~ 0.041;
  * the plate is the low (z < 0.012) connected region carrying the red ring pixels.
The target bowl is the bowl whose centre is nearest the ramekin centre.
"""
from __future__ import annotations

import logging
from typing import TypedDict

import numpy as np
from scipy import ndimage
from gap import NodeContext

log = logging.getLogger(__name__)


def _quat_to_mat(q):
    x, y, z, w = q["x"], q["y"], q["z"], q["w"]
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _cloud(cam):
    K = np.asarray(cam["intrinsics"], float)
    dep = np.asarray(cam["depth"], float)
    if dep.ndim == 3:
        dep = dep[..., 0]
    H, W = dep.shape
    Rm = _quat_to_mat(cam["pose"]["rotation"])
    t = np.array([cam["pose"]["position"][a] for a in "xyz"], float)
    v, u = np.mgrid[0:H, 0:W]
    pc = np.stack([(u - K[0, 2]) / K[0, 0] * dep, (v - K[1, 2]) / K[1, 1] * dep, dep], -1)
    return (pc.reshape(-1, 3) @ Rm.T + t).reshape(H, W, 3)


def _fit_circle(xy):
    A = np.c_[2 * xy[:, 0], 2 * xy[:, 1], np.ones(len(xy))]
    b = (xy ** 2).sum(1)
    s, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = s[0], s[1]
    r = float(np.sqrt(max(s[2] + cx * cx + cy * cy, 0.0)))
    res = float(np.median(np.abs(np.hypot(xy[:, 0] - cx, xy[:, 1] - cy) - r)))
    return float(cx), float(cy), r, res


def _rings(P, roi, lo, hi, rmin, rmax, min_px=40, exclude=(), excl_r=0.0):
    z = P[..., 2]
    m = roi & (z > lo) & (z < hi)
    for ex, ey in exclude:
        m &= np.hypot(P[..., 0] - ex, P[..., 1] - ey) > excl_r
    lab, n = ndimage.label(m, structure=np.ones((3, 3)))
    out = []
    for i in range(1, n + 1):
        sel = lab == i
        if sel.sum() < min_px:
            continue
        cx, cy, r, res = _fit_circle(P[sel][:, :2])
        if rmin <= r <= rmax and res < 0.006:
            out.append(dict(x=cx, y=cy, r=r, res=res, n=int(sel.sum())))
    merged = []
    for c in sorted(out, key=lambda c: -c["n"]):
        if all(np.hypot(c["x"] - m_["x"], c["y"] - m_["y"]) > 0.03 for m_ in merged):
            merged.append(c)
    return merged


class Output(TypedDict):
    bowl_center: dict
    plate_center: dict
    ramekin_center: dict
    table_z: float


def run(ctx: NodeContext, cameras: list) -> Output:
    cam = next(c for c in cameras if "eye_in_hand" not in str(c.get("name")))
    P = _cloud(cam)
    rgb = np.asarray(cam["rgb"]).astype(int)
    roi = (P[..., 0] > 0.2) & (P[..., 0] < 1.05) & (np.abs(P[..., 1]) < 0.5)
    z = P[..., 2]
    # table height: mode of low points in the ROI
    zt = z[roi & (z < 0.0) & (z > -0.05)]
    table_z = float(np.median(zt)) if zt.size else -0.012

    bowls = _rings(P, roi, table_z + 0.0455, table_z + 0.057, 0.040, 0.062)
    rams = _rings(P, roi, table_z + 0.032, table_z + 0.043, 0.032, 0.052,
                  exclude=[(b["x"], b["y"]) for b in bowls], excl_r=0.060)
    rams = [r for r in rams if 0.036 <= r["r"] <= 0.047 and r["n"] >= 150]
    if len(bowls) < 1 or not rams:
        raise RuntimeError(f"vision: bowls={bowls} ramekins={rams}")
    ram = max(rams, key=lambda r: r["n"])
    bowl = min(bowls, key=lambda b: np.hypot(b["x"] - ram["x"], b["y"] - ram["y"]))

    low = roi & (z > table_z + 0.0015) & (z < table_z + 0.024)
    for o in bowls + rams:
        low &= np.hypot(P[..., 0] - o["x"], P[..., 1] - o["y"]) > 0.062
    red = (rgb[..., 0] > 110) & (rgb[..., 0] - rgb[..., 1] > 45) & (rgb[..., 0] - rgb[..., 2] > 45)
    lab, n = ndimage.label(low, structure=np.ones((3, 3)))
    plate, best = None, 0
    for i in range(1, n + 1):
        sel = lab == i
        k = int((sel & red).sum())
        if k > best:
            xy = P[sel][:, :2]
            best = k
            plate = dict(x=float((xy[:, 0].min() + xy[:, 0].max()) / 2),
                         y=float((xy[:, 1].min() + xy[:, 1].max()) / 2),
                         span_x=float(np.ptp(xy[:, 0])), span_y=float(np.ptp(xy[:, 1])),
                         n=int(sel.sum()), red=k)
    if plate is None or best < 50:
        raise RuntimeError(f"vision: plate not found (red px={best})")
    log.info("scene", extra={"data": {"bowls": bowls, "ramekins": rams, "plate": plate,
                                      "table_z": table_z, "target": bowl}})
    return {
        "bowl_center": {"x": bowl["x"], "y": bowl["y"], "z": table_z},
        "plate_center": {"x": plate["x"], "y": plate["y"], "z": table_z},
        "ramekin_center": {"x": ram["x"], "y": ram["y"], "z": table_z},
        "table_z": table_z,
    }
