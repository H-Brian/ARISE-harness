"""Hover above the grasp point on the bowl rim with the jaws open and the closing
axis radial, so one finger goes inside the bowl wall and one outside it.

The grasp point is on the rim along `grasp_dir_deg` (azimuth of the radial
direction, robot-base frame). The default 153 deg points along the drawer's
width (across the pull axis), where the gap between the rim and the drawer side
wall is widest, and toward the robot so the wrist turns little from rest.
"""
import math, logging
from typing import TypedDict
import numpy as np
from gap import NodeContext


def _move(ctx, pose, log=None, max_steps=0, tol=0.0, linear=True):
    """Servo to a pose; a stall on contact is an expected outcome, verified by the caller."""
    try:
        if linear:
            ctx.tool("robot.go_to_pose_cartesian", pose=pose)
        else:
            ctx.tool("robot.go_to_pose", pose=pose, max_steps=int(max_steps), tolerance=float(tol))
        return "ok"
    except Exception as e:  # ToolError: stall / budget
        if log is not None:
            log.info("move_stalled", extra={"data": {"err": str(e)[:300]}})
        return "stalled"

log = logging.getLogger(__name__)


class Output(TypedDict):
    grasp_xy: dict
    rotation: dict
    radial: dict


def _mat_to_quat(M):
    tr = M[0, 0] + M[1, 1] + M[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2; w = 0.25 * s
        x = (M[2, 1] - M[1, 2]) / s; y = (M[0, 2] - M[2, 0]) / s; z = (M[1, 0] - M[0, 1]) / s
    elif M[0, 0] > M[1, 1] and M[0, 0] > M[2, 2]:
        s = math.sqrt(1.0 + M[0, 0] - M[1, 1] - M[2, 2]) * 2; w = (M[2, 1] - M[1, 2]) / s
        x = 0.25 * s; y = (M[0, 1] + M[1, 0]) / s; z = (M[0, 2] + M[2, 0]) / s
    elif M[1, 1] > M[2, 2]:
        s = math.sqrt(1.0 + M[1, 1] - M[0, 0] - M[2, 2]) * 2; w = (M[0, 2] - M[2, 0]) / s
        x = (M[0, 1] + M[1, 0]) / s; y = 0.25 * s; z = (M[1, 2] + M[2, 1]) / s
    else:
        s = math.sqrt(1.0 + M[2, 2] - M[0, 0] - M[1, 1]) * 2; w = (M[1, 0] - M[0, 1]) / s
        x = (M[0, 2] + M[2, 0]) / s; y = (M[1, 2] + M[2, 1]) / s; z = 0.25 * s
    return {"x": float(x), "y": float(y), "z": float(z), "w": float(w)}


def run(ctx: NodeContext, bowl_center: dict, bowl_rim_z: float, grasp_dir_deg: float = 153.0,
        rim_radius: float = 0.047, hover_dz: float = 0.05,
        pad_offset: float = 0.107, open_fraction: float = 1.0,
        frame_yaw_offset_deg: float = 90.0, debug_dump: str = "") -> Output:
    a = math.radians(grasp_dir_deg)
    d = np.array([math.cos(a), math.sin(a), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    # Hand frame: measured from the wrist camera, the jaws of this connector's TCP
    # frame close along the frame axis that is `frame_yaw_offset_deg` away from y.
    b = a + math.radians(frame_yaw_offset_deg)
    yv = np.array([math.cos(b), math.sin(b), 0.0])
    x = np.cross(yv, z)
    M = np.stack([x, yv, z], axis=1)
    rot = _mat_to_quat(M)
    gx = bowl_center["x"] + rim_radius * d[0]
    gy = bowl_center["y"] + rim_radius * d[1]
    ctx.tool("robot.set_grip", fraction=open_fraction, settle_steps=0)
    r = _move(ctx, {"position": {"x": gx, "y": gy, "z": bowl_rim_z + hover_dz + pad_offset}, "rotation": rot}, log)
    ee = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    _o = ctx.tool("robot.get_observation")
    log.info("hover_state", extra={"data": {"proprio": [float(v) for v in _o["arms"][0]["proprio_state"]], "frac": float(_o["arms"][0]["gripper_fraction"])}})
    log.info("approach", extra={"data": {"target": [gx, gy, bowl_rim_z + hover_dz + pad_offset], "ee": ee, "resp": str(r)[:400]}})
    return {"grasp_xy": {"x": gx, "y": gy}, "rotation": rot, "radial": {"x": float(d[0]), "y": float(d[1]), "z": 0.0}}
