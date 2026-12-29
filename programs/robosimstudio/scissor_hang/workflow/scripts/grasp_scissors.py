"""Top-down pinch of the scissors' blades just below the hinge, then lift (vision-derived pose)."""
import os
import sys
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import mat, move_joint, move_linear, pose, settle  # noqa: E402


class Output(TypedDict):
    status: str
    ee_at_grasp: dict
    gripper_fraction: float
    reason: str


def run(ctx: NodeContext, grasp_pose: dict, up: Any = (0.0, 0.0, 1.0), arm_id: int = 0,
        approach_h: float = 0.08, lift_h: float = 0.10, close_settle: int = 30,
        min_fraction: float = 0.03) -> Output:
    G = mat(grasp_pose)
    u = np.asarray(up, float)
    u /= np.linalg.norm(u)
    pre = G.copy()
    pre[:3, 3] += u * approach_h
    ctx.tool("robot.open_gripper", settle_steps=10, arm_id=arm_id)
    move_joint(ctx, pre, arm_id, max_step=0.06)
    move_linear(ctx, G, arm_id, step_m=0.006)
    settle(ctx, arm_id, max_steps=9)
    at = ctx.tool("robot.get_ee_pose", arm_id=arm_id)
    ctx.tool("robot.close_gripper", settle_steps=int(close_settle), arm_id=arm_id)
    g = ctx.tool("robot.get_gripper", arm_id=arm_id)
    frac = float(g.get("position", g.get("fraction", 0.0)) if isinstance(g, dict) else g)
    lift = G.copy()
    lift[:3, 3] += u * lift_h
    move_linear(ctx, lift, arm_id, step_m=0.008)
    g2 = ctx.tool("robot.get_gripper", arm_id=arm_id)
    frac2 = float(g2.get("position", g2.get("fraction", 0.0)) if isinstance(g2, dict) else g2)
    ok = frac2 > min_fraction
    if not ok:
        raise RuntimeError(f"grasp missed: gripper closed to {frac:.3f}->{frac2:.3f}; raw={g2}")
    return {"status": "grasped" if ok else "missed", "ee_at_grasp": at.get("pose", at) if isinstance(at, dict) else at,
            "gripper_fraction": frac2,
            "reason": "" if ok else f"gripper closed to {frac:.3f}->{frac2:.3f} (nothing between the jaws); raw={g2}"}
