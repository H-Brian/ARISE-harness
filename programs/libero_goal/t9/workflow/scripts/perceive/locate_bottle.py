"""Locate the upright wine bottle's axis from depth: the neck/cork points standing high above the
table near the bottle's start area, seen by the wrist camera (top-down) and the agentview camera.
Returns the axis xy, the top height and the base height (the support plane). Camera-derived only."""

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation


class Output(TypedDict):
    route: str
    axis_xy: list
    axis_top: dict
    top_z: float
    base_z: float
    n_points: int
    per_camera: dict
    evidence: str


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
    table_z: float = -0.012,
    roi_center: Any = (0.46, -0.05),
    roi_radius_m: float = 0.10,
    band_m: Any = (0.115, 0.175),
) -> Output:
    per: dict[str, Any] = {}
    best = None
    for cam in observation.get("cameras") or []:
        p = _world_points(cam)
        h = p[:, 2] - table_z
        d = np.hypot(p[:, 0] - roi_center[0], p[:, 1] - roi_center[1])
        q = p[(h > band_m[0]) & (h < band_m[1]) & (d < roi_radius_m)]
        if len(q) < 20:
            per[cam["name"]] = {"n": int(len(q))}
            continue
        # keep the dominant cluster around the median
        med = np.median(q[:, :2], axis=0)
        q = q[np.hypot(q[:, 0] - med[0], q[:, 1] - med[1]) < 0.025]
        top = float(np.percentile(q[:, 2], 99))
        xy = np.median(q[:, :2], axis=0)
        if cam["name"] == "agentview":
            # agentview sees the neck from +x; the neck axis lies ~one neck radius behind the seen surface
            xy = xy - np.array([0.005, 0.0])
        per[cam["name"]] = {"n": int(len(q)), "xy": [float(xy[0]), float(xy[1])], "top_z": top}
        if best is None or (cam["name"] == "agentview" and len(q) >= 50):
            best = (xy, top, len(q), cam["name"])
    if best is None:
        raise RuntimeError(f"locate_bottle: no bottle neck points in either camera: {per}")
    xy, top, n, name = best
    return {"route": "found", "axis_xy": [float(xy[0]), float(xy[1])],
            "axis_top": {"x": float(xy[0]), "y": float(xy[1]), "z": float(top)}, "top_z": float(top), "base_z": float(table_z),
            "n_points": int(n), "per_camera": per,
            "evidence": f"bottle axis ({xy[0]:.3f},{xy[1]:.3f}) top {top:.3f} from {name} ({n} pts)"}
