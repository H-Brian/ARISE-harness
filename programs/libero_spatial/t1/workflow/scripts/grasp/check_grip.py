"""Decide from proprioception whether the jaws closed on the bowl wall (not on air)."""
from __future__ import annotations

import logging
from typing import TypedDict

from gap import NodeContext

log = logging.getLogger(__name__)


def _fraction(resp) -> float:
    if isinstance(resp, (int, float)):
        return float(resp)
    if isinstance(resp, dict):
        for k in ("position", "fraction", "gripper_fraction", "open_fraction", "value"):
            if k in resp:
                return float(resp[k])
    raise RuntimeError(f"check_grip: unreadable gripper state {resp!r}")


class Output(TypedDict):
    held: bool
    gripper_fraction: float
    grasp_tcp: dict


def run(ctx: NodeContext, min_fraction: float = 0.02) -> Output:
    raw = ctx.tool("robot.get_gripper")
    frac = _fraction(raw)
    ee = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    log.info("grip", extra={"data": {"raw": repr(raw)[:300], "fraction": frac, "ee": ee}})
    return {"held": frac > min_fraction, "gripper_fraction": frac, "grasp_tcp": dict(ee)}
