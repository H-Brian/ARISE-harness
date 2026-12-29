"""Plan a rim grasp on a bowl from its perceived box (vision only).

The bowl (~107 mm wide) is wider than the jaw span (80 mm), so the jaws pinch
its wall: the TCP is put over the wall on one side (default -y), closing
radially (inner finger inside the bowl, outer finger outside). Heights come
from the perceived support surface (the OBB base sits on it).
Returns pregrasp / grasp / lift poses and the bowl-centre offset from the TCP,
which the place step uses to centre the bowl on the plate.
"""
import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    pregrasp_pose: dict
    grasp_pose: dict
    lift_pose: dict
    bowl_offset: dict
    support_z: float
    grasp_rotation: dict


def _pose(x, y, z, rot):
    return {"position": {"x": float(x), "y": float(y), "z": float(z)}, "rotation": dict(rot)}


def run(
    ctx: NodeContext,
    bowl_obb: dict,
    wall_radius_m: float = 0.047,
    tip_height_m: float = 0.026,      # fingertips above the support surface: clears the bowl's lower inner wall (~20 mm), pads on the upper wall
    tcp_above_tip_m: float = 0.116,   # TCP above the fingertips (measured: tips stall on the table at TCP z = surface + 0.116)
    hover_m: float = 0.06,
    lift_m: float = 0.09,
    side_deg: float = -90.0,          # grasp the wall on the bowl's -y side
    close_heading_offset_deg: float = 0.0,
    keep_start_rotation: bool = True,
    held_pull_m: float = 0.009,
) -> Output:
    c = bowl_obb["center"]
    support_z = float(c["z"]) - float(bowl_obb["extent"]["z"])
    cx, cy = float(c["x"]), float(c["y"])
    # wall point at side_deg around the bowl centre; the jaws must close radially there.
    a = np.radians(side_deg)
    gx, gy = cx + wall_radius_m * np.cos(a), cy + wall_radius_m * np.sin(a)
    # measured on this arm: grasp_frame(close_heading_deg=h) spreads the jaws along world heading h+90,
    # so h = side_deg - 90 closes them across the wall at that side (180 for the -y side = the start yaw).
    heading = float(side_deg - 90.0 + close_heading_offset_deg)
    if keep_start_rotation:
        # the start wrist yaw already spreads the jaws along world y (= heading 180): keeping it
        # exactly avoids a wrist rotation that the OSC servo trades against translation
        rot = ctx.tool("robot.get_ee_pose")["pose"]["rotation"]
    else:
        rot = ctx.tool("robot.grasp_frame", approach={"x": 0.0, "y": 0.0, "z": -1.0},
                       close_heading_deg=heading)["rotation"]
    gz = support_z + tip_height_m + tcp_above_tip_m
    out = {
        "pregrasp_pose": _pose(gx, gy, gz + hover_m, rot),
        "grasp_pose": _pose(gx, gy, gz, rot),
        "lift_pose": _pose(gx, gy, gz + lift_m, rot),
        # the closing jaws pull the wall ~9 mm toward the TCP (measured over 28 dev placements)
        "bowl_offset": {"x": (wall_radius_m - held_pull_m) * -np.cos(a), "y": (wall_radius_m - held_pull_m) * -np.sin(a), "z": 0.0},
        "support_z": support_z,
        "grasp_rotation": dict(rot),
    }
    log.info("rim_grasp", extra={"data": {"bowl_c": [cx, cy, support_z], "grasp": [gx, gy, gz], "heading": heading}})
    return out
