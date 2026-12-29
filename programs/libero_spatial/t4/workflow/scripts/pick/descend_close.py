"""Straight-down descent onto the rim, close the jaws, and confirm from the jaw
opening that something is between the fingers (fully closed = missed the rim)."""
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
    status: str
    grip_fraction: float
    tcp_z: float


def run(ctx: NodeContext, grasp_xy: dict, rotation: dict, bowl_rim_z: float,
        grasp_depth: float = 0.03, close_settle: int = 14, descend_steps: int = 18, min_fraction: float = 0.003,
        pad_offset: float = 0.107, debug_dump: str = "") -> Output:
    z = bowl_rim_z - grasp_depth + pad_offset
    r = _move(ctx, {"position": {"x": grasp_xy["x"], "y": grasp_xy["y"], "z": z}, "rotation": rotation}, log, max_steps=descend_steps, tol=0.003, linear=False)
    ctx.tool("robot.close_gripper", settle_steps=close_settle)
    arm = ctx.tool("robot.get_observation")["arms"][0]
    q = [float(v) for v in arm["proprio_state"]]
    g = q[-2] - q[-1]   # finger gap (m) from the two finger joints
    log.info("gripper_resp", extra={"data": {"frac": g, "proprio": [float(v) for v in arm["proprio_state"]]}})
    ee = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    log.info("descend_close", extra={"data": {"target_z": z, "ee": ee, "grip": g, "resp": str(r)[:300]}})
    status = "closed" if g > min_fraction else "empty"
    return {"status": status, "grip_fraction": g, "tcp_z": float(ee["z"])}
