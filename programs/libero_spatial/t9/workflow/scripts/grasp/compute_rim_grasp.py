"""Top-down rim grasp for a bowl too wide for the jaws.

The jaws straddle the bowl wall: the TCP is put on the rim circle on the side
``side_heading_deg`` points to (from the bowl centre), and the closing axis is
radial, so one pad is inside the wall and one outside. The wrist rotation comes
from robot.grasp_frame (this hand's closing axis); of the two equivalent jaw
headings (h, h+180) the one nearer the current wrist is used so the hover leg
does not spin the wrist.

``finger_drop_m`` is the distance from the pose robot.get_ee_pose reports to the
point between the fingertip pads, along the approach (measured on this arm:
ee pose z minus the public TCP z in the observation, 0.107 m).

``jaw_heading_offset_deg``: on this connector the jaws were observed to close
90 deg from the heading robot.grasp_frame is asked for (at the start pose the
fingers stand apart along world y while grasp_frame reports close axis x), so
the requested heading is offset by the measured amount.
"""
import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    hover_pose: dict
    grasp_pose: dict
    rim_offset: dict
    grip_above_bottom_m: float
    heading_deg: float


def _rot(q):
    return Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]])


def run(ctx: NodeContext, bowl_center: Any, bowl_radius: float = 0.047, side_heading_deg: float = 180.0,
        grasp_depth_m: float = 0.02, bowl_height_m: float = 0.0505, finger_drop_m: float = 0.107,
        hover_m: float = 0.07, radius_bias_m: float = 0.0,
        jaw_heading_offset_deg: float = 0.0, side_toward_base: bool = False) -> Output:
    cx, cy, top = float(bowl_center["x"]), float(bowl_center["y"]), float(bowl_center["z"])
    r = float(np.clip(float(bowl_radius) + radius_bias_m, 0.040, 0.052))
    if side_toward_base:
        # side_heading_deg is then measured from the direction pointing from the bowl to the arm's
        # base (the frame origin): the near rim needs the least reach, the far rim stretches the elbow
        side_heading_deg = float(np.degrees(np.arctan2(-cy, -cx))) + side_heading_deg
    h = np.radians(side_heading_deg)
    u = np.array([np.cos(h), np.sin(h)])
    gx, gy = cx + r * u[0], cy + r * u[1]
    cur = ctx.tool("robot.get_ee_pose")["pose"]["rotation"]
    cands = []
    for hd in (side_heading_deg + jaw_heading_offset_deg, side_heading_deg + jaw_heading_offset_deg + 180.0):
        rot = ctx.tool("robot.grasp_frame", approach=[0.0, 0.0, -1.0], close_heading_deg=float(hd))["rotation"]
        ang = float((_rot(rot) * _rot(cur).inv()).magnitude())
        cands.append((ang, hd, rot))
    ang, hd, rot = min(cands, key=lambda t: t[0])
    grip_z = top - grasp_depth_m
    ee_z = grip_z + finger_drop_m
    grasp = {"position": {"x": gx, "y": gy, "z": ee_z}, "rotation": rot}
    hover = {"position": {"x": gx, "y": gy, "z": ee_z + hover_m}, "rotation": rot}
    out = {"hover_pose": hover, "grasp_pose": grasp,
           "rim_offset": {"x": gx - cx, "y": gy - cy, "z": 0.0},
           "grip_above_bottom_m": bowl_height_m - grasp_depth_m, "heading_deg": float(hd)}
    log.info("rim_grasp", extra={"data": {**out, "wrist_turn_rad": ang}})
    return out
