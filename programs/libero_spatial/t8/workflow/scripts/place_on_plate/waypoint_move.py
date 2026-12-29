"""Lift, then translate above the drop XY (adapted transporting-objects waypoint_move).

Two legs: a straight vertical lift at the current XY, then one IK move to
above the drop. A leg that stalls short (reach limit / posture trade-off) is
not fatal as long as the hand ended within ``fail_m`` of where it was sent;
the following lowering leg starts from wherever it is.
"""
import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    done: bool
    miss_m: float


def _p(pose):
    return np.array([pose["position"][k] for k in ("x", "y", "z")], dtype=float)


def run(ctx: NodeContext, lift_pose: dict, above_pose: dict, tolerance: float = 0.01, retract_radius: float = 0.77,
        fail_m: float = 0.03) -> Output:
    notes = []
    try:
        ctx.tool("robot.go_to_pose_cartesian", pose=lift_pose)
    except Exception as exc:  # noqa: BLE001
        notes.append(str(exc)[:160])
    cur = _p(ctx.tool("robot.get_ee_pose")["pose"])
    rad = float(np.linalg.norm(cur[:2]))
    if rad > retract_radius:
        # far grasp: pull the hand in toward the base first so the elbow leaves
        # its stop before the lateral leg (a stretched arm stalls on it)
        inner = cur[:2] * (retract_radius - 0.06) / rad
        mid = {"position": {"x": float(inner[0]), "y": float(inner[1]), "z": float(lift_pose["position"]["z"])},
               "rotation": above_pose["rotation"]}
        try:
            ctx.tool("robot.go_to_pose", pose=mid, tolerance=float(tolerance))
        except Exception as exc:  # noqa: BLE001
            notes.append(str(exc)[:160])
    try:
        ctx.tool("robot.go_to_pose", pose=above_pose, tolerance=float(tolerance))
    except Exception as exc:  # noqa: BLE001
        notes.append(str(exc)[:160])
    got = _p(ctx.tool("robot.get_ee_pose")["pose"])
    miss = float(np.linalg.norm(got[:2] - _p(above_pose)[:2]))
    log.info("waypoint", extra={"data": {"miss_xy_m": miss, "got": got.tolist(), "notes": notes}})
    if miss > fail_m:
        raise RuntimeError(f"BLOCKED: above-plate leg ended {miss:.3f} m short: {notes}")
    return {"done": True, "miss_m": miss}
