"""Top-down rim grasp for a bowl (specialised grasping-direct-ik align-then-descend).

The parallel jaw straddles the bowl wall: the tool centre goes to the wall
(perceived outer rim radius minus `wall_inset_m`) on the side `side_deg`
(0 = +x, 180 = towards the robot), the jaws close radially, and the pads sit
`depth_below_rim_m` under the perceived rim. The wrist keeps the top-down
rotation it has now, turned about world z only as far as the side needs.
"""
from typing import Any, TypedDict
import logging
import math

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    pregrasp_pose: dict
    grasp_pose: dict
    lift_pose: dict
    grasp_offset_xy: dict
    side_deg: float


def _pose(p, q) -> dict:
    return {"position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])},
            "rotation": {"x": float(q[0]), "y": float(q[1]), "z": float(q[2]), "w": float(q[3])}}


def run(ctx: NodeContext, bowl_center: dict, bowl_radius: float, bowl_top_z: float, table_z: float,
        ee_pose: dict, side_deg: float = 90.0, wall_inset_m: float = 0.006,
        depth_below_rim_m: float = 0.018, tcp_length_m: float = 0.1068,
        pregrasp_height_m: float = 0.06, lift_height_m: float = 0.10) -> Output:
    # Exactly top-down hand whose jaws close along world y (this connector's
    # home wrist, minus its ~2 deg tilt): measured from the wrist image, where
    # the fingers sit at the image's left/right edges = world +-y; in this
    # frame the jaws close along the hand's x axis.
    R0 = Rotation.from_quat([0.70710678, -0.70710678, 0.0, 0.0])
    close0 = R0.apply([1.0, 0.0, 0.0])
    th = math.radians(side_deg)
    radial = np.array([math.cos(th), math.sin(th), 0.0])
    # smallest yaw that aligns the closing axis with +-radial
    a0 = math.atan2(close0[1], close0[0])
    yaw = math.atan2(math.sin(th - a0), math.cos(th - a0))
    if yaw > math.pi / 2:
        yaw -= math.pi
    elif yaw < -math.pi / 2:
        yaw += math.pi
    q = (Rotation.from_euler("z", yaw) * R0).as_quat()
    c = np.array([bowl_center["x"], bowl_center["y"]])
    rw = float(bowl_radius) - wall_inset_m
    gxy = c + rw * radial[:2]
    gz = float(bowl_top_z) - depth_below_rim_m + tcp_length_m
    out = {
        "pregrasp_pose": _pose([gxy[0], gxy[1], gz + pregrasp_height_m], q),
        "grasp_pose": _pose([gxy[0], gxy[1], gz], q),
        "lift_pose": _pose([gxy[0], gxy[1], gz + lift_height_m], q),
        "grasp_offset_xy": {"x": float(c[0] - gxy[0]), "y": float(c[1] - gxy[1]), "z": 0.0},
        "side_deg": float(side_deg),
    }
    log.info("rim grasp", extra={"data": {"grasp": [float(gxy[0]), float(gxy[1]), gz], "yaw_deg": math.degrees(yaw)}})
    return out
