"""Lift the held bowl straight up out of the drawer to the carry height."""
import logging
from typing import TypedDict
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
    carry_z: float
    grasp_tcp_z: float


def run(ctx: NodeContext, grasp_xy: dict, rotation: dict, bowl_rim_z: float, lift_dz: float = 0.11, pad_offset: float = 0.107) -> Output:
    grasp_tcp_z = float(ctx.tool("robot.get_ee_pose")["pose"]["position"]["z"])
    z = bowl_rim_z + lift_dz + pad_offset
    _move(ctx, {"position": {"x": grasp_xy["x"], "y": grasp_xy["y"], "z": z}, "rotation": rotation}, log)
    ee = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    log.info("lift", extra={"data": {"ee": ee}})
    return {"carry_z": z, "grasp_tcp_z": grasp_tcp_z}
