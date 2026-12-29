"""Left arm: pinch the tape's annulus rim (one finger in the hole, one outside) top-down and lift it.

grasping-direct-ik pattern: pre-rotate at a stand-off above the rim point, set the jaws only as wide as
the wall needs, straight orientation-locked descent, close, verify the jaws stopped on the wall (not
fully closed), straight lift. The rim point is on the ring's -y side (toward the right arm), the jaws
close radially (along world y) so the ring hangs from the pinch once the hand turns for the handover.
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
    grasp: dict
    evidence: str


def run(ctx: NodeContext, tape: dict, arm_id: int = 0, grip_height_m: float = 0.013,
        jaw_clearance_m: float = 0.010, standoff_m: float = 0.06, lift_to_m: float = 0.10,
        closed_frac_min: float = 0.03, free_step: float = 0.08, approach_step: float = 0.035,
        rim_dir: Any = (0.0, -1.0, 0.0)) -> Output:
    c = np.asarray(tape["center"], float)
    ro, ri = float(tape["r_out"]), float(tape["r_in"])
    rm = 0.5 * (ro + ri)
    wall = ro - ri
    u = G.vec(rim_dir)
    u[2] = 0
    u /= np.linalg.norm(u)
    a = c + rm * u
    n = np.asarray(tape["plane_normal"], float)
    p0 = np.asarray(tape["plane_point"], float)
    a_z = p0[2] - (n[0] * (a[0] - p0[0]) + n[1] * (a[1] - p0[1])) / n[2]
    grasp_p = np.array([a[0], a[1], a_z + grip_height_m])
    # closing axis = radial direction; sign chosen so the hand keeps the survey roll (camera side)
    yax = -u
    Gp = G.frame((0, 0, -1), yax, grasp_p)
    Sp = Gp.copy()
    Sp[2, 3] += standoff_m
    ok, why = G.move(ctx, Sp, arm_id, "joint", step=free_step, n=20)
    if not ok:
        return {"route": "unreachable", "grasp": {}, "evidence": f"stand-off: {why}"}
    width = float(np.clip(wall + 2 * jaw_clearance_m, 0.02, 0.08))
    ctx.tool("robot.set_grip", arm_id=arm_id, width_m=width, settle_steps=2)
    ok, why = G.move(ctx, Gp, arm_id, "linear", step=approach_step, n=12)
    if not ok:
        return {"route": "unreachable", "grasp": {}, "evidence": f"descent: {why}"}
    got = G.ee(ctx, arm_id)
    dp, da = G.pose_error(got, Gp)
    ctx.tool("robot.close_gripper", arm_id=arm_id, settle_steps=12)
    frac = float(ctx.tool("robot.get_gripper", arm_id=arm_id).get("position", 0.0))
    if frac < closed_frac_min:
        ctx.tool("robot.open_gripper", arm_id=arm_id, settle_steps=10)
        G.move(ctx, Sp, arm_id, "linear", step=free_step, n=10)
        return {"route": "missed", "grasp": {"frac": frac},
                "evidence": f"jaws closed fully (fraction {frac:.3f}); reach error {dp * 1000:.1f} mm"}
    up = got.copy()
    up[2, 3] = max(got[2, 3] + 0.04, lift_to_m)
    ok, why = G.move(ctx, up, arm_id, "linear", step=approach_step, n=10)
    frac2 = float(ctx.tool("robot.get_gripper", arm_id=arm_id).get("position", 0.0))
    grasp = {"tcp_at_close": G.pose(got), "rim_point": a.tolist(), "rim_dir": u.tolist(), "r_mid": rm,
             "wall": wall, "r_out": ro, "r_in": ri, "height": float(tape.get("height", 0.024)),
             "grip_height_m": grip_height_m, "frac": frac, "frac_lifted": frac2, "jaw_width": width,
             "reach_error_mm": dp * 1000}
    if frac2 < closed_frac_min:
        return {"route": "dropped", "grasp": grasp, "evidence": f"jaws closed fully after the lift ({frac2:.3f})"}
    return {"route": "grasped", "grasp": grasp,
            "evidence": f"rim pinched {dp * 1000:.1f} mm from the commanded pose, jaw fraction {frac:.3f} -> "
                        f"{frac2:.3f} after the lift; wall {wall * 1000:.1f} mm, jaws opened {width * 1000:.0f} mm"}
