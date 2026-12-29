"""Move the fingertip point (TCP) of the hand to a point given as a perceived anchor plus offsets, keeping
the hand's current (top-down) orientation.

target = (x, y) from ``xy`` (+ ``dxy``), z = ``z_ref`` + ``dz``; with
``keep_xy`` the hand moves straight up/down at its current XY. Every number
the target is built from is a perceived quantity or the arm's own reading.
The servo raises if the arm stalls; ``tolerate_stall`` turns that into a
logged, non-fatal result (used where contact is expected, e.g. lowering an
object onto a surface).
"""

from __future__ import annotations

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)


class Output(TypedDict):
    reached: bool
    ee_pose: dict
    target: list
    tip: list


def _tip_offset(ctx: NodeContext, rot: dict) -> np.ndarray:
    """World vector from the reported hand pose to the fingertip TCP, from the
    arm's own description (tcp_offset along the hand's approach axis)."""
    arm = ctx.tool("robot.describe_arm")
    off = arm.get("tcp_offset") or {"x": 0.0, "y": 0.0, "z": -0.1}
    reach = float(np.linalg.norm([off["x"], off["y"], off["z"]]))
    R = Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]]).as_matrix()
    return R @ np.array([0.0, 0.0, reach])


def run(
    ctx: NodeContext,
    z_ref: Any = 0.0,
    dz: float = 0.0,
    xy: Any = None,
    dxy: Any = None,
    keep_xy: bool = False,
    from_current: bool = False,
    toward_base: float = 0.0,
    max_steps: int = 0,
    tolerate_stall: bool = False,
    min_z: Any = None,
) -> Output:
    ee = ctx.tool("robot.get_ee_pose")["pose"]
    off = _tip_offset(ctx, ee["rotation"])
    p0 = ee["position"]
    cur = {"x": float(p0["x"]) + off[0], "y": float(p0["y"]) + off[1], "z": float(p0["z"]) + off[2]}
    if from_current or keep_xy or xy is None:
        x, y = float(cur["x"]), float(cur["y"])
    else:
        x, y = (float(xy["x"]), float(xy["y"])) if isinstance(xy, dict) else (float(xy[0]), float(xy[1]))
    if dxy is not None and not keep_xy:  # offsets apply to an anchor or to the current point
        x += float(dxy[0])
        y += float(dxy[1])
    if toward_base:
        # pull the target radially toward the arm's own column (robot base at
        # the connector origin), where the arm has more reach
        r = float(np.hypot(x, y))
        if r > 1e-6:
            x -= float(toward_base) * x / r
            y -= float(toward_base) * y / r
    z = (float(cur["z"]) if z_ref is None else float(z_ref)) + float(dz)
    if min_z is not None:
        z = max(z, float(min_z))
    pose = {"position": {"x": x - off[0], "y": y - off[1], "z": z - off[2]}, "rotation": ee["rotation"]}
    reached = True
    try:
        ctx.tool("robot.go_to_pose", pose=pose, max_steps=int(max_steps))
    except Exception as exc:  # noqa: BLE001
        if not tolerate_stall:
            raise RuntimeError(f"move to ({x:.3f},{y:.3f},{z:.3f}) failed: {exc}") from exc
        reached = False
        logger.info("stall tolerated", extra={"data": {"target": [x, y, z], "err": str(exc)[:200]}})
    after = ctx.tool("robot.get_ee_pose")["pose"]
    p = dict(after["position"])
    p = {"x": float(p["x"]) + off[0], "y": float(p["y"]) + off[1], "z": float(p["z"]) + off[2]}
    logger.info("move", extra={"data": {"target": [round(x, 4), round(y, 4), round(z, 4)],
                                        "at": [round(float(p["x"]), 4), round(float(p["y"]), 4),
                                               round(float(p["z"]), 4)], "reached": reached}})
    return {"reached": reached, "ee_pose": after, "target": [x, y, z],
            "tip": [float(p["x"]), float(p["y"]), float(p["z"])]}
