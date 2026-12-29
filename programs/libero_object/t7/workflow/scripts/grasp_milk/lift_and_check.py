"""Lift the closed gripper straight up (lift_z is a fingertip height) and check that something is held.

The check reads the arm's own proprioception (the two finger joint positions at
the end of `proprio_state`), never the simulator: jaws that closed on nothing
end at ~0 opening, jaws on the carton stop at its width. (`gripper_fraction`
on this connector reads 0 whenever the close command is active, so it cannot
tell a grasp from a miss.)
"""
from __future__ import annotations

import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    jaw_opening_m: float
    lift_z: float


def _tip_offset(ctx: NodeContext, extra_m: float) -> float:
    off = ctx.tool("robot.describe_arm").get("tcp_offset") or {}
    return float((off.get("x", 0.0) ** 2 + off.get("y", 0.0) ** 2 + off.get("z", 0.0) ** 2) ** 0.5) + float(extra_m)


def _opening(ctx: NodeContext) -> float:
    arm = (ctx.tool("robot.get_observation").get("arms") or [{}])[0]
    q = np.asarray(arm.get("proprio_state"), dtype=float).ravel()
    return float(abs(q[-2] - q[-1])) if q.size >= 2 else -1.0


def run(ctx: NodeContext, lift_z: float = 0.27, min_opening_m: float = 0.015, tip_extra_m: float = 0.008) -> Output:
    w0 = _opening(ctx)
    pose = ctx.tool("robot.get_ee_pose")["pose"]
    p, rot = pose["position"], pose["rotation"]
    try:
        ctx.tool("robot.go_to_pose_cartesian",
                 pose={"position": {"x": p["x"], "y": p["y"], "z": float(lift_z) + _tip_offset(ctx, tip_extra_m)},
                       "rotation": rot})
    except Exception as exc:  # noqa: BLE001
        logger.warning("lift leg stalled", extra={"data": {"error": str(exc)[:300]}})
    w1 = _opening(ctx)
    logger.info("grip", extra={"data": {"opening_closed_m": w0, "opening_lifted_m": w1}})
    route = "held" if w1 >= min_opening_m else "empty"
    return {"route": route, "jaw_opening_m": w1, "lift_z": float(lift_z)}
