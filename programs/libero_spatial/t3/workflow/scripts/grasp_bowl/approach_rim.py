"""Hover above the bowl's near rim and descend straight down so the jaws straddle the wall.

The jaws close along the hand's tool-x axis in this connector's TCP frame (measured on video: at the
reset pose the fingers spread along world y). The grasp point is the rim point on that axis, so one finger goes inside
the bowl and one outside. The hand keeps its current (reset) top-down orientation: the bowl
is round, so no yaw is needed, and not rotating keeps the wrist far from its stops.
"""
import logging
from typing import Any, TypedDict

import numpy as np
from scipy.spatial.transform import Rotation

from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    grasp_point: dict
    offset: dict
    tcp_z: float
    reached_err: float
    observation: Any


def _p(v):
    return np.array([v["x"], v["y"], v["z"]], dtype=float)


def _d(a):
    return {"x": float(a[0]), "y": float(a[1]), "z": float(a[2])}


def run(ctx: NodeContext, bowl_center: dict, bowl_top_z: float, rim_radius: float = 0.045,
        grasp_depth: float = 0.022, hover: float = 0.07, move_tol: float = 0.01,
        max_steps: int = 60, jaw_axis_local: list | None = None,
        side_sign: float = 1.0, grip_point_below_tcp: float = 0.107) -> Output:
    ee = ctx.tool("robot.get_ee_pose")["pose"]
    rot = ee["rotation"]
    R = Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]]).as_matrix()
    axis = R @ np.array(jaw_axis_local or [1.0, 0.0, 0.0], dtype=float)
    axis[2] = 0.0
    axis /= np.linalg.norm(axis)
    # side_sign picks which end of the jaw line grasps the rim: +1 = the +y (plate) side.
    if axis[1] * side_sign < 0:
        axis = -axis
    c = _p(bowl_center)
    g = c + rim_radius * axis
    # The connector TCP is 0.107 m above the robosuite grip site between the fingertips
    # (GAP runtime contract), so every height below is a grip-site height plus that offset.
    tcp_z = bowl_top_z - grasp_depth + grip_point_below_tcp
    pre = {"position": _d([g[0], g[1], bowl_top_z + hover + grip_point_below_tcp]), "rotation": rot}
    ctx.tool("robot.go_to_pose", pose=pre, tolerance=move_tol, max_steps=max_steps)
    tgt = {"position": _d([g[0], g[1], tcp_z]), "rotation": rot}
    ctx.tool("robot.go_to_pose", pose=tgt, tolerance=0.004, max_steps=40)
    now = _p(ctx.tool("robot.get_ee_pose")["pose"]["position"])
    err = float(np.linalg.norm(now - _p(tgt["position"])))
    log.info("rim_approach", extra={"data": {"grasp_point": g.tolist(), "tcp_z": tcp_z, "err": err}})
    return {"grasp_point": _d([g[0], g[1], tcp_z]), "offset": _d(g - c), "tcp_z": tcp_z,
            "reached_err": err,
            "observation": ctx.tool("robot.get_observation")}
