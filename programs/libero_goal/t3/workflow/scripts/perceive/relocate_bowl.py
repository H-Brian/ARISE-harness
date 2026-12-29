"""Re-find the parked bowl on the table from the scene camera's depth (rim circle fit near where it was
released); if the arm hides it from that camera, fall back to the release estimate."""
from typing import Any, TypedDict
import logging
import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    bowl_center: dict
    rim_z: float
    radius: float
    source: str


def _world(cam):
    depth = np.asarray(cam["depth"], dtype=np.float64)
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0)
    z = np.where(valid, depth, 0.0)
    pc = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], -1)
    r, p = cam["pose"]["rotation"], cam["pose"]["position"]
    R = Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix()
    return (pc @ R.T + np.array([p["x"], p["y"], p["z"]]))[valid]


def run(ctx: NodeContext, staged_center: dict, rim_z: float, radius: float, table_z: float,
        camera_name: str = "agentview", min_rim_points: int = 120) -> Output:
    obs = ctx.tool("robot.get_observation")
    cams = obs.get("cameras") or []
    if isinstance(cams, dict):
        cams = list(cams.values())
    cam = next((c for c in cams if c.get("name") == camera_name), None)
    P = _world(cam)
    sx, sy = float(staged_center["x"]), float(staged_center["y"])
    tz = float(table_z)
    sel = (np.hypot(P[:, 0] - sx, P[:, 1] - sy) < 0.075) & (P[:, 2] > tz + 0.02) & (P[:, 2] < tz + 0.07)
    Q = P[sel]
    out = {"bowl_center": {"x": sx, "y": sy, "z": float(rim_z)}, "rim_z": float(rim_z), "radius": float(radius),
           "source": "release_estimate"}
    if len(Q) >= min_rim_points:
        ztop = np.percentile(Q[:, 2], 99.5)
        rim = Q[Q[:, 2] > ztop - 0.006]
        if len(rim) >= 40:
            A = np.c_[2 * rim[:, 0], 2 * rim[:, 1], np.ones(len(rim))]
            c = np.linalg.lstsq(A, (rim[:, :2] ** 2).sum(1), rcond=None)[0]
            r = float(np.sqrt(max(c[2] + c[0] ** 2 + c[1] ** 2, 0.0)))
            if 0.045 < r < 0.062 and np.hypot(c[0] - sx, c[1] - sy) < 0.03:
                rz = float(np.median(rim[:, 2]))
                out = {"bowl_center": {"x": float(c[0]), "y": float(c[1]), "z": rz}, "rim_z": rz, "radius": r,
                       "source": "camera"}
    log.info("relocate", extra={"data": {"n": int(len(Q)), **out}})
    return out
