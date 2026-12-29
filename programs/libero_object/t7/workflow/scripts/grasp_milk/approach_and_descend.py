"""Top-down approach over the perceived carton and a straight-Z descent to the grasp height.

Specialization of `grasping-direct-ik` / `grasping-with-planner`'s align-then-descend:
the wrist keeps the top-down rotation it starts with (its jaw-closing axis is
already square to the carton's faces), travels to a hover point above the
carton, then descends straight down so the open jaws straddle the carton body.
Heights derive from the perceived carton top and are fingertip heights; the hand
pose is offset by the arm's stated hand-to-TCP distance.
"""
from __future__ import annotations

import logging
import math
from typing import Any, TypedDict

from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    grasp_position: dict
    hover_z: float
    reached_error_m: float


def _go(ctx: NodeContext, x: float, y: float, z: float, rot: dict) -> float:
    try:
        ctx.tool("robot.go_to_pose_cartesian",
                 pose={"position": {"x": float(x), "y": float(y), "z": float(z)}, "rotation": rot})
    except Exception as exc:  # noqa: BLE001  - a stalled servo still leaves the arm somewhere useful
        logger.warning("cartesian leg stalled", extra={"data": {"error": str(exc)[:300]}})
    p = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    return math.sqrt((p["x"] - x) ** 2 + (p["y"] - y) ** 2 + (p["z"] - z) ** 2)


def _tip_offset(ctx: NodeContext, extra_m: float) -> float:
    """Vertical distance hand-pose -> fingertip centre for a top-down hand.

    The connector's EE pose is the hand frame; robot.describe_arm states the
    hand-to-TCP offset. ``extra_m`` is the pad-centre margin measured once.
    """
    off = ctx.tool("robot.describe_arm").get("tcp_offset") or {}
    return float((off.get("x", 0.0) ** 2 + off.get("y", 0.0) ** 2 + off.get("z", 0.0) ** 2) ** 0.5) + float(extra_m)


def run(
    ctx: NodeContext,
    target_center: Any = None,
    target_top_z: float = 0.13,
    grasp_depth_below_top_m: float = 0.06,
    hover_above_top_m: float = 0.05,
    min_grasp_z: float = 0.03,
    tip_extra_m: float = 0.008,
) -> Output:
    if not target_center:
        raise RuntimeError("no target_center")
    x, y = float(target_center["x"]), float(target_center["y"])
    rot = ctx.tool("robot.get_ee_pose")["pose"]["rotation"]
    tip = _tip_offset(ctx, tip_extra_m)
    hover_z = float(target_top_z) + float(hover_above_top_m)          # fingertip height
    e1 = _go(ctx, x, y, hover_z + tip, rot)
    gz = max(float(min_grasp_z), float(target_top_z) - float(grasp_depth_below_top_m))
    e2 = _go(ctx, x, y, gz + tip, rot)
    logger.info("approach", extra={"data": {"hover_err": e1, "grasp_err": e2, "grasp_tip_z": gz, "tip_offset": tip}})
    if e2 > 0.5:
        raise RuntimeError(f"descend stopped {e2*1000:.0f} mm short of the grasp pose")
    return {"grasp_position": {"x": x, "y": y, "z": gz}, "hover_z": hover_z, "reached_error_m": e2}
