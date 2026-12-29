"""Plan a top-down rim grasp on the perceived bowl.

The bowl's centre is hollow, so the jaws straddle the rim wall: the grasp point sits on
the rim circle at a chosen bearing, the jaws close radially (across the thin wall), and
the TCP goes `grip_depth_m` below the perceived rim top. Of the two jaw rolls that close
along the same line, the one nearer the current wrist yaw is used.
"""
import math
from typing import Any
import numpy as np
from gap import NodeContext
from typing import TypedDict as _TD


class Output(_TD, total=False):
    pass

from scipy.spatial.transform import Rotation


def _q(r):
    return np.array([r["x"], r["y"], r["z"], r["w"]], float)


def run(ctx: NodeContext, bowl_center: Any = None, bowl_radius: float = 0.047,
        bowl_top_z: float = 0.04, table_z: float = -0.011, bearing_deg: float = 135.0,
        rim_inset_m: float = 0.002, grip_depth_m: float = 0.018, hover_m: float = 0.10,
        jaw_heading_correction_deg: float = 90.0) -> Output:
    ee = ctx.tool("robot.get_ee_pose")["pose"]
    cur = Rotation.from_quat(_q(ee["rotation"]))
    r = min(max(float(bowl_radius), 0.04), 0.056) - rim_inset_m
    th = math.radians(bearing_deg)
    gx = bowl_center["x"] + r * math.cos(th)
    gy = bowl_center["y"] + r * math.sin(th)
    best = None
    for h in (bearing_deg, bearing_deg + 180.0):
        # measured: on this hand the jaws travel 90 deg from the heading grasp_frame is asked for
        fr = ctx.tool("robot.grasp_frame", close_heading_deg=float(h + jaw_heading_correction_deg))
        ang = (Rotation.from_quat(_q(fr["rotation"])) * cur.inv()).magnitude()
        if best is None or ang < best[0]:
            best = (ang, fr["rotation"], h)
    rot = best[1]
    gz = max(float(bowl_top_z) - grip_depth_m, table_z + 0.012)
    grasp = {"position": {"x": gx, "y": gy, "z": gz}, "rotation": rot}
    pre = {"position": {"x": gx, "y": gy, "z": gz + hover_m}, "rotation": rot}
    return {"grasp_pose": grasp, "pregrasp_pose": pre, "close_heading_deg": best[2],
            "grasp_offset": {"x": gx - bowl_center["x"], "y": gy - bowl_center["y"], "z": gz - table_z},
            "wrist_turn_deg": math.degrees(best[0])}
