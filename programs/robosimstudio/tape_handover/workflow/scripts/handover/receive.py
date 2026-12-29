"""Right arm: take the hanging ring by its bottom rim (one finger inside the hole, one outside),
then the left hand opens and backs away.

The right hand comes from -y with its fingers pointing +y and the jaws closing vertically across the
bottom rim, stands off, approaches in a straight orientation-locked line, closes, checks the jaws
stopped on the wall, and only then the left gripper opens and the left hand retreats along +y.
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
    receive_pose: dict
    held: dict
    evidence: str


def run(ctx: NodeContext, grasp: dict, present_pose: dict, left_arm: int = 0, right_arm: int = 1,
        penetration_m: float = 0.014, standoff_m: float = 0.06, jaw_clearance_m: float = 0.010,
        free_step: float = 0.06, approach_step: float = 0.035, closed_frac_min: float = 0.03,
        retreat_m: float = 0.08) -> Output:
    L = G.mat(present_pose)
    rm = float(grasp["r_mid"])
    wall = float(grasp["wall"])
    grip_h = float(grasp.get("grip_height_m", 0.013))
    # the ring's far face sits grip_h beyond the left fingertips along the left approach (-y)
    zL = L[:3, 2]
    far_face = L[:3, 3] + grip_h * zL
    bottom = L[:3, 3] - 2.0 * rm * np.array([0.0, 0.0, 1.0])
    target = np.array([bottom[0], far_face[1] + penetration_m, bottom[2]])
    Gp = G.frame((0, 1, 0), (0, 0, 1), target)
    Sp = Gp.copy()
    Sp[1, 3] -= standoff_m
    width = float(np.clip(wall + 2 * jaw_clearance_m, 0.02, 0.08))
    here = G.ee(ctx, right_arm)
    if G.pose_error(here, Sp)[0] > 0.004:
        ctx.tool("robot.set_grip", arm_id=right_arm, width_m=width, settle_steps=2)
        ok, why = G.move(ctx, Sp, right_arm, "joint", step=free_step, n=30)
        if not ok:
            return {"route": "unreachable", "receive_pose": {}, "held": {}, "evidence": f"right stand-off: {why}"}
    ok, why = G.move(ctx, Gp, right_arm, "linear", step=approach_step, n=12)
    if not ok:
        return {"route": "unreachable", "receive_pose": {}, "held": {}, "evidence": f"right approach: {why}"}
    got = G.ee(ctx, right_arm)
    dp, _ = G.pose_error(got, Gp)
    ctx.tool("robot.close_gripper", arm_id=right_arm, settle_steps=12)
    frac = float(ctx.tool("robot.get_gripper", arm_id=right_arm).get("position", 0.0))
    if frac < closed_frac_min:
        ctx.tool("robot.open_gripper", arm_id=right_arm, settle_steps=8)
        G.move(ctx, Sp, right_arm, "linear", step=free_step, n=10)
        return {"route": "missed", "receive_pose": G.pose(got), "held": {"frac": frac},
                "evidence": f"right jaws closed fully ({frac:.3f}); reach error {dp * 1000:.1f} mm"}
    ctx.tool("robot.open_gripper", arm_id=left_arm, settle_steps=8)
    back = L.copy()
    back[:3, 3] = L[:3, 3] - retreat_m * zL
    G.move(ctx, back, left_arm, "linear", step=free_step, n=10, settle=False)
    frac2 = float(ctx.tool("robot.get_gripper", arm_id=right_arm).get("position", 0.0))
    held = {"tcp": G.pose(G.ee(ctx, right_arm)), "frac": frac, "frac_after_release": frac2, "r_mid": rm,
            "wall": wall, "r_out": grasp.get("r_out"), "height": grasp.get("height", 0.024),
            "penetration_m": penetration_m}
    if frac2 < closed_frac_min:
        return {"route": "dropped", "receive_pose": G.pose(got), "held": held,
                "evidence": f"right jaws closed fully after the left let go ({frac2:.3f})"}
    return {"route": "received", "receive_pose": G.pose(got), "held": held,
            "evidence": f"right pinched the bottom rim {dp * 1000:.1f} mm from the command, fraction {frac:.3f} "
                        f"-> {frac2:.3f} after the left opened"}
