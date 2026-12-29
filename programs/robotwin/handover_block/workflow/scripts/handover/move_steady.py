"""Move one arm to an end pose while holding the hand's orientation along the way.

RoboTwin's planner is free to reach a pose through any joint solution; for the short approach,
lift and set-down moves it sometimes winds the wrist roll a full turn, which spins whatever the jaws
hold about the approach axis. Each entry of ``constraints`` (RoboTwin's constraint_pose, CuRobo's
held pose components: rx, ry, rz, x, y, z of the target end pose) is tried in turn - e.g. first a
straight line along the end pose's x, then orientation only. If none plans, the move is planned
unconstrained (twice if need be: the planner is not deterministic) unless ``allow_free`` is false,
in which case the node fails. The wrist-roll change is logged either way.
"""
from __future__ import annotations

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    constraint: Any
    wrist_turn: float
    frames: int


def run(ctx: NodeContext, arm_id: int, pose: dict, constraints: Any = ((1, 1, 1, 0, 0, 0),),
        allow_free: bool = True, attempts: int = 2) -> Output:
    q0 = np.asarray(ctx.tool("robot.get_joint_state", arm_id=arm_id)["positions"], float)
    r, used = None, None
    for c in constraints or ():
        try:
            r = ctx.tool("robot.go_to_pose", arm_id=arm_id, pose=pose, constraint=list(c))
            used = list(c)
            break
        except Exception as e:  # constrained plan infeasible: nothing moved
            log.info("constrained plan failed", extra={"data": {"constraint": list(c), "error": repr(e)[:300]}})
    if r is None and not allow_free:
        raise RuntimeError(f"no constrained path to the pose ({len(constraints)} constraints tried)")
    for attempt in range(attempts):
        if r is not None:
            break
        try:
            r = ctx.tool("robot.go_to_pose", arm_id=arm_id, pose=pose)
        except Exception as e:  # the planner is not deterministic: a second request can succeed
            log.info("plan failed", extra={"data": {"attempt": attempt, "error": repr(e)[:300]}})
            if attempt == attempts - 1:
                raise
    q1 = np.asarray(ctx.tool("robot.get_joint_state", arm_id=arm_id)["positions"], float)
    turn = float(q1[5] - q0[5])
    frames = int(r.get("frames", 0)) if isinstance(r, dict) else 0
    log.info("move", extra={"data": {"constraint": used, "wrist_turn": turn,
                                     "max_joint_change": float(np.max(np.abs(q1 - q0))), "frames": frames}})
    return {"constraint": used, "wrist_turn": turn, "frames": frames}
