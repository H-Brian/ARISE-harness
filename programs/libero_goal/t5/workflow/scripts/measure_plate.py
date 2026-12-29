"""Measure the plate from the wrist camera above the goal (verification).

Plate = flat blob (4..25 mm above the fitted table) of plate size; from straight
above its centre is the middle of its footprint. Error = goal - plate. Inside
tolerance -> route 'ok', otherwise 'correct' with the measured plate centre
(the caller moves the plate again from there).
"""
from typing import Any, TypedDict
import logging
import numpy as np
from gap import NodeContext
from scipy.ndimage import binary_opening, label
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)



class Output(TypedDict):
    route: str
    plate_center: list
    error_xy: list
    evidence: str


def _frame(cameras, name):
    if isinstance(cameras, dict):
        cameras = list(cameras.values())
    return next((c for c in cameras or [] if c.get("name") == name), None)


def _pose_matrix(pose):
    rot, pos = pose["rotation"], pose["position"]
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]]).as_matrix()
    m[:3, 3] = [pos["x"], pos["y"], pos["z"]]
    return m


def run(ctx: NodeContext, cameras: Any = None, arms: Any = None, target_xy: Any = None,
        table_z: float = -0.012, camera_name: str = "robot0_eye_in_hand",
        tol_x_m: float = 0.02, tol_y_m: float = 0.006) -> Output:
    cam = _frame(cameras, camera_name)
    depth = np.asarray(cam["depth"], dtype=np.float64)
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0.05)
    z = np.where(valid, depth, 0.0)
    pc = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], axis=-1)
    m = _pose_matrix(cam["pose"])
    world = pc @ m[:3, :3].T + m[:3, 3]
    hgt = np.where(valid, world[..., 2] - table_z, np.nan)
    mask = binary_opening(valid & (hgt > 0.004) & (hgt < 0.025), iterations=2)
    lab, n = label(mask, structure=np.ones((3, 3), dtype=bool))
    t = np.array(target_xy, dtype=float)
    best, cands = None, []
    for i in range(1, n + 1):
        mm = lab == i
        if mm.sum() < 300:
            continue
        p = world[mm][:, :2]
        lo, hi = np.percentile(p, 1, axis=0), np.percentile(p, 99, axis=0)
        size = hi - lo
        c = 0.5 * (lo + hi)
        cands.append([round(float(v), 3) for v in [*c, *size]])
        if 0.10 < size[0] < 0.18 and 0.10 < size[1] < 0.18:
            if best is None or np.linalg.norm(c - t) < np.linalg.norm(best - t):
                best = c
    if best is None:
        raise RuntimeError(f"plate not found from the wrist view; flat blobs={cands}")
    err = t - best
    ok = abs(err[0]) <= tol_x_m and abs(err[1]) <= tol_y_m
    out: Output = {
        "route": "ok" if ok else "correct",
        "plate_center": [float(best[0]), float(best[1])],
        "error_xy": [float(err[0]), float(err[1])],
        "evidence": f"blobs={cands}",
    }
    log.info("plate_measure", extra={"data": {"route": out["route"], "plate": out["plate_center"],
                                              "err": out["error_xy"]}})
    return out
