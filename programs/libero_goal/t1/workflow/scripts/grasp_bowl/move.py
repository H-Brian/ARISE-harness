"""Straight Cartesian servo move that tolerates a near-miss.

robot.go_to_pose_cartesian raises when the OSC servo stalls (no progress for
25 ticks) even if it stopped a few millimetres short - the steady-state error
of a 150 kp servo under a light contact. This node accepts a stall within
`accept_m` of the target (logging the residual) and re-raises otherwise, with
the measured miss in the message.
"""
from typing import Any, TypedDict
import logging
import math

from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    reached: bool
    miss_m: float
    pose: dict


def run(ctx: NodeContext, pose: dict, accept_m: float = 0.015) -> Output:
    reached = True
    try:
        ctx.tool("robot.go_to_pose_cartesian", pose=pose)
    except Exception as e:  # stall / not converged
        reached = False
        err = str(e)
    cur = ctx.tool("robot.get_ee_pose")["pose"]
    p, t = cur["position"], pose["position"]
    miss = math.sqrt(sum((p[k] - t[k]) ** 2 for k in "xyz"))
    log.info("move", extra={"data": {"reached": reached, "miss_m": round(miss, 4),
                                     "at": [round(p[k], 4) for k in "xyz"]}})
    if not reached and miss > accept_m:
        raise RuntimeError(f"move stopped {miss * 1000:.1f} mm short (> {accept_m * 1000:.0f} mm): {err[:200]}")
    return {"reached": reached, "miss_m": miss, "pose": cur}
