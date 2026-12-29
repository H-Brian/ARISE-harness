"""Look (agentview depth) for an upright bottle standing on the cabinet top.

Counts depth points 3-18 cm above the perceived cabinet top within
``radius_m`` of where the bottle was set down, and reads their top height:
an upright bottle reaches ~15 cm. Reports placed / not_placed; the decision
uses camera data only.
"""

from __future__ import annotations

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    n_points: int
    top_above_cabinet: float
    center: list


def _world(cam: dict[str, Any]) -> np.ndarray:
    depth = np.asarray(cam["depth"], dtype=np.float64)
    if depth.ndim == 3:
        depth = depth[..., 0]
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0.05) & (depth < 5.0)
    z = depth
    pc = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], axis=-1)[valid]
    r, p = cam["pose"]["rotation"], cam["pose"]["position"]
    R = Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix()
    return pc @ R.T + np.array([p["x"], p["y"], p["z"]])


def run(ctx: NodeContext, place_xy: Any, cabinet_top_z: float, radius_m: float = 0.07,
        camera_name: str = "agentview") -> Output:
    obs = ctx.tool("robot.get_observation")
    cams = obs.get("cameras") or []
    if isinstance(cams, dict):
        cams = list(cams.values())
    cam = next(c for c in cams if c.get("name") == camera_name)
    pts = _world(cam)
    if isinstance(place_xy, dict):  # Vec3 or [x, y(, z)]
        place_xy = [place_xy["x"], place_xy["y"]]
    ee = obs["arms"][0]["ee_pose"]["position"]
    h = pts[:, 2] - float(cabinet_top_z)
    d = np.hypot(pts[:, 0] - float(place_xy[0]), pts[:, 1] - float(place_xy[1]))
    sel = (h > 0.03) & (h < 0.18) & (d < radius_m) & (pts[:, 2] < float(ee["z"]) - 0.08)
    n = int(sel.sum())
    top = float(np.percentile(h[sel], 98)) if n > 20 else 0.0
    c = np.median(pts[sel][:, :2], axis=0).tolist() if n > 20 else [0.0, 0.0]
    route = "placed" if (n > 60 and top > 0.11) else "not_placed"
    logger.info("verify", extra={"data": {"n": n, "top": top, "center": c, "route": route}})
    return {"route": route, "n_points": n, "top_above_cabinet": top, "center": c}
