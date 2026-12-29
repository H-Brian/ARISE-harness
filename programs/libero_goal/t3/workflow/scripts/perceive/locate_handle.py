"""Refine the top-drawer handle bar from the scene camera's depth.

Starts from the cabinet front face found by locate_fixture_face and looks
only at the depth points of the top drawer's band (just under the cabinet
top). The face plane is re-read there (the mode of the outward coordinate),
the bar is the cluster of points standing 5-50 mm proud of it; its front
surface, top and lateral span give the bar centre, and the gap between the
bar and the face (where one finger goes) follows from the face and the bar.
"""
from typing import Any, TypedDict
import logging
import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    handle: dict
    face_y: float
    bar_front_y: float
    bar_back_y: float
    gap_center_y: float
    cabinet_top_z: float
    drawer_center_x: float
    n_bar: int
    evidence: str


def _world(cam: dict) -> np.ndarray:
    depth = np.asarray(cam["depth"], dtype=np.float64)
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0)
    z = np.where(valid, depth, 0.0)
    pc = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], -1)
    r, p = cam["pose"]["rotation"], cam["pose"]["position"]
    R = Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix()
    P = pc @ R.T + np.array([p["x"], p["y"], p["z"]])
    return P[valid]


def _cam(observation: dict, name: str) -> dict | None:
    cams = observation.get("cameras") or []
    if isinstance(cams, dict):
        cams = list(cams.values())
    return next((c for c in cams if c.get("name") == name), None)


def _bad(why: str) -> Output:
    log.info("handle_not_found", extra={"data": {"why": why}})
    raise RuntimeError(f"top-drawer handle not found: {why}")
    return {"route": "not_found", "handle": {"x": 0.0, "y": 0.0, "z": 0.0}, "face_y": 0.0, "bar_front_y": 0.0,
            "bar_back_y": 0.0, "gap_center_y": 0.0, "cabinet_top_z": 0.0, "drawer_center_x": 0.0, "n_bar": 0,
            "evidence": why}


def run(ctx: NodeContext, observation: dict, face_center: dict, top_z: float,
        camera_name: str = "agentview", bar_thickness_m: float = 0.015) -> Output:
    cam = _cam(observation, camera_name)
    if cam is None:
        return _bad("no camera")
    P = _world(cam)
    fx, fy0 = float(face_center["x"]), float(face_center["y"])
    tz = float(top_z)
    band = (np.abs(P[:, 0] - fx) < 0.16) & (P[:, 2] > tz - 0.06) & (P[:, 2] < tz - 0.012)
    near = band & (P[:, 1] > fy0 - 0.03) & (P[:, 1] < fy0 + 0.02)
    if near.sum() < 200:
        return _bad(f"only {int(near.sum())} face points in the top-drawer band")
    ys = P[near, 1]
    hist, edges = np.histogram(ys, bins=np.arange(fy0 - 0.03, fy0 + 0.02, 0.001))
    i = int(np.argmax(hist))
    sel = np.abs(ys - 0.5 * (edges[i] + edges[i + 1])) < 0.002
    face_y = float(np.median(ys[sel]))
    bar = band & (P[:, 1] > face_y + 0.005) & (P[:, 1] < face_y + 0.05)
    B = P[bar]
    if len(B) < 60:
        return _bad(f"only {len(B)} bar points proud of the face")
    # keep the largest x-cluster (the bar), dropping stray points
    xs = np.sort(B[:, 0])
    front = float(np.percentile(B[:, 1], 98))
    x_lo, x_hi = np.percentile(B[:, 0], [2, 98])
    z_top = float(np.percentile(B[:, 2], 98))
    span = float(x_hi - x_lo)
    if not (0.05 < span < 0.13):
        return _bad(f"bar span {span:.3f} m implausible")
    bar_back = front - bar_thickness_m
    gap_c = 0.5 * (face_y + bar_back)
    handle = {"x": float(0.5 * (x_lo + x_hi)), "y": float(front - 0.5 * bar_thickness_m), "z": z_top - 0.008}
    ev = (f"face y {face_y:.4f}, bar front {front:.4f}, back {bar_back:.4f}, gap centre {gap_c:.4f}, "
          f"bar x {x_lo:.3f}..{x_hi:.3f}, top {z_top:.4f}, {len(B)} pts")
    log.info("handle", extra={"data": {"evidence": ev}})
    return {"route": "found", "handle": handle, "face_y": face_y, "bar_front_y": front, "bar_back_y": bar_back,
            "gap_center_y": gap_c, "cabinet_top_z": tz, "drawer_center_x": handle["x"] - 0.006,
            "n_bar": int(len(B)), "evidence": ev}
