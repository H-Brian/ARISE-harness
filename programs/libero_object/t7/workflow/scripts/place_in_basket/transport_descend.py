"""Carry the held carton over the basket and descend inside the walls (release is place_release).

Specialization of `transporting-objects`' walled-container path
(transport_descend_linear -> place_release): lateral move at a carry height that
clears the perceived rim with the hanging carton, a straight-Z descent until the
carton bottom is just above the basket floor region, then open.
"""
from __future__ import annotations

import logging
import math
from typing import Any, TypedDict

from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    place_position: dict


def _tip_offset(ctx: NodeContext, extra_m: float) -> float:
    """Vertical distance hand-pose -> fingertip centre for a top-down hand.

    The connector's EE pose is the hand frame; robot.describe_arm states the
    hand-to-TCP offset. ``extra_m`` is the pad-centre margin measured once.
    """
    off = ctx.tool("robot.describe_arm").get("tcp_offset") or {}
    return float((off.get("x", 0.0) ** 2 + off.get("y", 0.0) ** 2 + off.get("z", 0.0) ** 2) ** 0.5) + float(extra_m)


def run(
    ctx: NodeContext,
    container_center: Any = None,
    container_rim_z: float = 0.14,
    grasp_position: Any = None,
    target_top_z: float = 0.13,
    carry_clearance_m: float = 0.03,
    release_below_rim_m: float = 0.0,
    tip_extra_m: float = 0.008,
) -> Output:
    pose = ctx.tool("robot.get_ee_pose")["pose"]
    rot, cur = pose["rotation"], pose["position"]
    tip = _tip_offset(ctx, tip_extra_m)
    cur_tip_z = float(cur["z"]) - tip
    # carton hangs this far below the TCP (grasp height above the floor = carton bottom)
    hang = float(grasp_position["z"]) if grasp_position else 0.07
    carry_z = max(cur_tip_z, float(container_rim_z) + hang + float(carry_clearance_m))  # fingertip
    bx, by = float(container_center["x"]), float(container_center["y"])
    ctx.tool("robot.go_to_pose_cartesian",
             pose={"position": {"x": bx, "y": by, "z": carry_z + tip}, "rotation": rot})
    rel_z = float(container_rim_z) - float(release_below_rim_m) + 0.0
    rel_z = max(rel_z, hang + 0.03)
    ctx.tool("robot.go_to_pose_cartesian",
             pose={"position": {"x": bx, "y": by, "z": rel_z + tip}, "rotation": rot})
    here = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    err = math.hypot(here["x"] - bx, here["y"] - by)
    logger.info("over basket", extra={"data": {"carry_z": carry_z, "release_z": rel_z, "xy_err": err, "z": here["z"]}})
    if err > 0.04:
        raise RuntimeError(f"transport stopped {err*1000:.0f} mm from the basket centre")
    return {"place_position": {"x": bx, "y": by, "z": float(here["z"])}}  # hand frame, for place_release
