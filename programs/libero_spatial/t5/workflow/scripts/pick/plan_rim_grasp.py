"""Plan a top-down rim grasp on the perceived bowl: one finger inside, one outside the wall,
jaws closing radially, on the rim side facing the arm (shortest reach, wall between pads)."""
from typing import Any, TypedDict
import logging, math

log = logging.getLogger(__name__)


class Output(TypedDict):
    grasp_pose: dict
    pregrasp_pose: dict
    grasp_offset: dict
    rotation: dict


def run(ctx, bowl_center: dict, bowl_radius: float, bowl_rim_z: float,
        side_deg: float = 180.0, wall_inset: float = 0.007, depth_below_rim: float = 0.022,
        pregrasp_dz: float = 0.07, tcp_above_pads: float = 0.107) -> Output:
    a = math.radians(side_deg)
    r = float(bowl_radius) - wall_inset
    ox, oy = r * math.cos(a), r * math.sin(a)
    gx, gy = bowl_center["x"] + ox, bowl_center["y"] + oy
    # jaws close along the radial direction (heading of the rim side)
    # the jaw axis is symmetric: of the two headings h and h+180 take the one nearest the current wrist
    cur = ctx.tool("robot.get_ee_pose")["pose"]["rotation"]
    best, rot, fr = None, None, None
    for h in (float(side_deg) % 360.0, (float(side_deg) + 180.0) % 360.0):
        f = ctx.tool("robot.grasp_frame", approach={"x": 0.0, "y": 0.0, "z": -1.0}, close_heading_deg=h)
        q = f["rotation"]
        dot = abs(q["w"] * cur["w"] + q["x"] * cur["x"] + q["y"] * cur["y"] + q["z"] * cur["z"])
        ang = 2.0 * math.degrees(math.acos(min(1.0, dot)))
        if best is None or ang < best:
            best, rot, fr = ang, q, f
    # connector TCP is the hand frame, tcp_above_pads above the fingertip pads (measured: raw eef + 0.107 m)
    gz = float(bowl_rim_z) - depth_below_rim + tcp_above_pads
    grasp = {"position": {"x": gx, "y": gy, "z": gz}, "rotation": rot}
    pre = {"position": {"x": gx, "y": gy, "z": gz + pregrasp_dz}, "rotation": rot}
    log.info("rim_grasp", extra={"data": {"grasp": grasp, "frame_raw": fr}})
    return {"grasp_pose": grasp, "pregrasp_pose": pre, "grasp_offset": {"x": ox, "y": oy, "z": gz - float(bowl_rim_z)}, "rotation": rot}
