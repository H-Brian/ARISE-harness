"""Open, pre-rotate above the grasp point, descend straight down, close, lift (grasping-direct-ik's
align-then-descend rule; arrival judged from the hand's own pose reading). Returns the TCP pose actually used at
the close and the peg's head/axis in that TCP frame (the jaws centre the bar across their closing axis)."""
import os
import sys
from typing import Any, TypedDict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pegvision as pv  # noqa: E402
from gap import NodeContext  # noqa: E402


class Output(TypedDict):
    route: str
    tcp_at_close: dict
    head_in_tcp: list
    axis_in_tcp: list
    lifted_pose: dict
    evidence: str


def run(ctx: NodeContext, grasp_pose: dict, pregrasp_pose: dict, grasp_yaw: float, peg_center: Any, peg_axis: Any,
        peg_half_length: float, head_sign: float = 1.0,
        lift_m: float = 0.12, lateral_keep: float = 0.5, close_settle: int = 12, reach_tol_m: float = 0.012, arm_id: int = 0) -> Output:
    ctx.tool("robot.set_grip", fraction=1.0, settle_steps=0, arm_id=arm_id)
    P = pv.pose_matrix(pregrasp_pose)
    G = pv.pose_matrix(grasp_pose)
    r1 = pv.servo_turning(ctx, P, float(grasp_yaw), arm_id)
    r2 = pv.servo(ctx, G, arm_id, max_steps=45)
    pv.wait_still(ctx, arm_id, max_steps=4)
    Tc = pv.ee_matrix(ctx, arm_id)
    dp, da = pv.pose_error(Tc, G)
    if dp > reach_tol_m or da > 5.0:
        pv.servo(ctx, P, arm_id)
        raise RuntimeError(f"missed: hand rested {dp * 1000:.1f} mm / {da:.1f} deg from the grasp pose "
                           f"(z {Tc[2, 3]:.4f} vs {G[2, 3]:.4f}); descend {r2['status'][:120]}")
    ctx.tool("robot.close_gripper", settle_steps=int(close_settle), arm_id=arm_id)
    U = Tc.copy()
    U[2, 3] += lift_m
    r3 = pv.servo(ctx, U, arm_id, max_steps=40)
    lifted = pv.ee_matrix(ctx, arm_id)
    # the peg in the TCP frame at the close: head = centre + L * axis
    c = pv.vec(peg_center)
    a = pv.vec(peg_axis)
    head_w = c + float(peg_half_length) * a
    R, t = Tc[:3, :3], Tc[:3, 3]
    h = R.T @ (head_w - t)
    h[0] *= float(lateral_keep)      # closing the jaws turns the bar part of the way square to them
    at = R.T @ a                     # the bar's axis in the TCP frame when the jaws met it
    ax = np.array([float(lateral_keep) * at[0], float(head_sign) * abs(at[1]), 0.0])
    ax /= np.linalg.norm(ax)
    return {"route": "grasped", "tcp_at_close": pv.pose_dict(Tc), "head_in_tcp": h.tolist(), "axis_in_tcp": ax.tolist(),
            "lifted_pose": pv.pose_dict(lifted),
            "evidence": f"pregrasp {r1['status'][:40]}, descend {r2['status'][:40]} ({dp * 1000:.1f} mm / {da:.1f} deg "
                        f"off), lift {r3['status'][:40]}; head in TCP {np.round(h, 4).tolist()}"}
