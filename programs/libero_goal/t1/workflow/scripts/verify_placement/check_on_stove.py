"""Is the bowl resting on the burner? (verifying-placement, specialised; camera only)

From the agentview depth: points within 90 mm (XY) of the perceived burner
centre standing 25-75 mm above the burner plate are the bowl's wall and rim if
it sits on the plate. Their top must be 40-65 mm above the plate (a bowl still
hanging in the hand is higher; one on the table is not here at all), and the
circle fit to the rim must be centred within `max_offset_m` of the burner.
Raises (-> not_placed) otherwise, with the measured numbers.
"""
from typing import Any, TypedDict
import logging

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    on_stove: bool
    offset_m: float


def _points(observation: Any, name: str) -> np.ndarray:
    cams = observation.get("cameras") or []
    if isinstance(cams, dict):
        cams = list(cams.values())
    cam = next(c for c in cams if c.get("name") == name)
    dep = np.asarray(cam["depth"], dtype=np.float64)
    K = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = dep.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(dep) & (dep > 0) & (dep < 3.0)
    pc = np.stack([(us - K[0, 2]) * dep / K[0, 0], (vs - K[1, 2]) * dep / K[1, 1], dep], -1)
    r, p = cam["pose"]["rotation"], cam["pose"]["position"]
    R = Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix()
    return (pc @ R.T + np.array([p["x"], p["y"], p["z"]]))[valid]


def run(ctx: NodeContext, observation: Any, stove_center: dict, stove_top_z: float,
        max_offset_m: float = 0.03) -> Output:
    P = _points(observation, "agentview")
    sx, sy = stove_center["x"], stove_center["y"]
    hp = P[:, 2] - stove_top_z
    near = np.hypot(P[:, 0] - sx, P[:, 1] - sy) < 0.09
    pts = P[near & (hp > 0.025) & (hp < 0.075)]
    if len(pts) < 300:
        raise RuntimeError(f"bowl not on the burner: only {len(pts)} points 25-75 mm above the plate")
    top = float(np.percentile(pts[:, 2] - stove_top_z, 99))
    rim = pts[(pts[:, 2] - stove_top_z) > top - 0.008]
    A = np.c_[2 * rim[:, 0], 2 * rim[:, 1], np.ones(len(rim))]
    c, *_ = np.linalg.lstsq(A, (rim[:, :2] ** 2).sum(1), rcond=None)
    rad = float(np.sqrt(max(c[2] + c[0] ** 2 + c[1] ** 2, 0.0)))
    off = float(np.hypot(c[0] - sx, c[1] - sy))
    log.info("on stove?", extra={"data": {"n": int(len(pts)), "top_above_plate": top, "rim_r": rad, "offset": off}})
    if not (0.04 < top < 0.065 and 0.035 < rad < 0.065 and off < max_offset_m):
        raise RuntimeError(f"bowl not seated on the burner: top {top * 1000:.0f} mm above plate, rim r {rad * 1000:.0f} mm, "
                           f"centre {off * 1000:.0f} mm from burner centre")
    return {"on_stove": True, "offset_m": off}
