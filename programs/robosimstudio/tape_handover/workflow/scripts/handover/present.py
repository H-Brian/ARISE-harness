"""Left arm presents the pinched ring for the handover while the right arm stages at its stand-off.

Left: carry the ring up and turn the hand so the fingers point at the right arm (-y), jaws closing
vertically; the ring then hangs in a vertical plane straight below the pinch, its bottom rim free.
Right (same time, robot.stream_dual): drive to the stand-off on the -y side of that bottom rim, fingers
pointing +y and jaws closing vertically, opened only as wide as the wall needs. The ring stays in the
air the whole time.
"""
import os
import sys
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common"))
import gaplib as G  # noqa: E402


class Output(TypedDict):
    route: str
    present_pose: dict
    stage_pose: dict
    evidence: str


def right_target(L: np.ndarray, grasp: dict, penetration_m: float) -> np.ndarray:
    """Right-hand grasp pose on the hanging ring's bottom rim, from the left hand's pose."""
    rm = float(grasp["r_mid"])
    grip_h = float(grasp.get("grip_height_m", 0.013))
    far_face = L[:3, 3] + grip_h * L[:3, 2]
    bottom = L[:3, 3] - 2.0 * rm * np.array([0.0, 0.0, 1.0])
    target = np.array([bottom[0], far_face[1] + penetration_m, bottom[2]])
    return G.frame((0, 1, 0), (0, 0, 1), target)


def run(ctx: NodeContext, grasp: dict, arm_id: int = 0, right_arm: int = 1,
        handover_point: Any = (0.36, -0.24, 0.27), penetration_m: float = 0.014, standoff_m: float = 0.06,
        jaw_clearance_m: float = 0.010, step: float = 0.06) -> Output:
    hp = G.vec(handover_point)
    T = G.frame((0, -1, 0), (0, 0, -1), hp)
    width = float(np.clip(float(grasp["wall"]) + 2 * jaw_clearance_m, 0.02, 0.08))
    tried = []
    for dz in (0.0, -0.03, 0.03):
        for dx in (0.0, 0.04, -0.04):
            Lt = T.copy()
            Lt[:3, 3] = hp + np.array([dx, 0.0, dz])
            pl = G.plan(ctx, "joint", Lt, arm_id, 30)
            if not G.plan_ok(pl):
                tried.append(f"left ({dx:+.2f},{dz:+.2f}): {pl.get('reason', '')}")
                continue
            S = right_target(Lt, grasp, penetration_m)
            S[1, 3] -= standoff_m
            pr = G.plan(ctx, "joint", S, right_arm, 30)
            if not G.plan_ok(pr):
                tried.append(f"right stand-off ({dx:+.2f},{dz:+.2f}): {pr.get('reason', '')}")
                continue
            ctx.tool("robot.set_grip", arm_id=right_arm, width_m=width, settle_steps=0)
            how = G.stream_two(ctx, {arm_id: pl, right_arm: pr}, step)
            G.wait_still(ctx, arm_id)
            got = G.ee(ctx, arm_id)
            frac = float(ctx.tool("robot.get_gripper", arm_id=arm_id).get("position", 0.0))
            if frac < 0.03:
                return {"route": "dropped", "present_pose": G.pose(got), "stage_pose": G.pose(S),
                        "evidence": f"jaws closed fully while presenting ({frac:.3f})"}
            return {"route": "presented", "present_pose": G.pose(got), "stage_pose": G.pose(S),
                    "evidence": f"presenting at {np.round(got[:3, 3], 3).tolist()} ({how}), jaw fraction "
                                f"{frac:.3f}; right staged {standoff_m * 1000:.0f} mm off the bottom rim"}
    return {"route": "unreachable", "present_pose": {}, "stage_pose": {}, "evidence": "; ".join(tried[:4])}
