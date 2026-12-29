"""Stall-tolerant motion step.

The arm servo raises when it stops improving within 5 mm of a low target (fingertips
bearing on the table or on the plate floor, or a steady few-mm offset at full reach).
For descents, pushes and drags that only need to get *close*, that is not a failure:
this node runs the move, and if the tool raises it reads the hand pose and accepts the
move when the hand is within ``accept_m`` of the target (route 'reached_close').
Anything farther re-raises with the measured error.

mode 'line'  -> robot.go_to_pose_cartesian (straight servoed line)
mode 'joint' -> robot.go_to_pose (IK + joint move, capped at max_steps control steps)
"""
from typing import Any, TypedDict
import logging
import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    error_m: float


def _err(ctx, pose):
    cur = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    t = pose["position"]
    return float(np.linalg.norm([cur["x"] - t["x"], cur["y"] - t["y"], cur["z"] - t["z"]]))


def run(ctx: NodeContext, pose: Any = None, mode: str = "line", accept_m: float = 0.015,
        max_steps: int = 40, tolerance: float = 0.01) -> Output:
    try:
        if mode == "joint":
            ctx.tool("robot.go_to_pose", pose=pose, tolerance=tolerance, max_steps=max_steps)
        else:
            ctx.tool("robot.go_to_pose_cartesian", pose=pose)
    except Exception as exc:  # stall / no convergence: judge by where the hand actually is
        e = _err(ctx, pose)
        if e <= accept_m:
            log.info("reached_close", extra={"data": {"error_m": e, "reason": str(exc)[:160]}})
            return {"route": "reached_close", "error_m": e}
        raise RuntimeError(f"move ended {e * 1000:.1f} mm from target (accept {accept_m * 1000:.0f} mm): {exc}") from exc
    e = _err(ctx, pose)
    return {"route": "reached", "error_m": e}
