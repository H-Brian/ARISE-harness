"""Thread one handle loop of the held scissors over the J hook and let go.

The loop's position in the hand comes from the pre-grasp perception (loop centre on the mat,
expressed in the TCP frame actually reached at the grasp). The hand is pitched so the scissors
stand up (handles above the hand, scissors plane parallel to the strip face), the loop is
brought in front of the hook with its upper inner edge above the J tip, pushed in until the loop
plane sits in the J's cup (between stem and tip), lowered onto the J bottom, released, and the
hand backs away.
"""
import os
import sys
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import frame_from_axes, mat, move_joint, move_linear, pose, settle  # noqa: E402


class Output(TypedDict):
    status: str
    report: dict


def _loop_target(hook: dict, d: float, z: float) -> np.ndarray:
    p0 = np.asarray(hook["face_p0"], float)
    n = np.asarray(hook["face_n"], float)
    hy = float(hook["y"])
    x = p0[0] + (d - n[1] * (hy - p0[1]) - n[2] * (z - p0[2])) / n[0]
    return np.array([x, hy, z])


def run(ctx: NodeContext, hook: dict, scissors: dict, ee_at_grasp: dict, arm_id: int = 0,
        up: Any = None, standoff: float = 0.07, d_bias: float = 0.0, top_clear: float = 0.010,
        rest_gap: float = 0.004, retreat: float = 0.08, park_wait: int = 10,
        tube_d: float = 0.0065) -> Output:
    u = np.asarray(up if up is not None else (0.0, 0.0, 1.0), float)
    u /= np.linalg.norm(u)
    n = np.asarray(hook["face_n"], float)
    n_h = n - (n @ u) * u
    n_h /= np.linalg.norm(n_h)
    Ga = mat(ee_at_grasp)
    loop = scissors["loop"]
    Lw = np.asarray(loop["center"], float)
    Lt = (np.linalg.inv(Ga) @ np.append(Lw, 1.0))[:3]
    half = 0.5 * float(loop["len_m"])
    ax_w = np.asarray(scissors["axis"], float)                 # blade tip -> handles, world
    h_t = Ga[:3, :3].T @ ax_w                                   # in the TCP frame
    sgn = 1.0 if h_t[0] >= 0 else -1.0
    R = frame_from_axes(sgn * u, -n_h, np.zeros(3))  # handles up, z_tcp into the face
    tip_inner = float(hook["tip_d"]) - tube_d
    d_t = 0.5 * (float(hook["stem_front_d"]) + tip_inner) + d_bias
    z1 = float(hook["tip_top_z"]) + top_clear - half          # loop centre while crossing the tip
    z2 = float(hook["z_bottom"]) + tube_d + rest_gap - half   # loop upper edge just above the J bottom

    def tcp_for(c: np.ndarray) -> np.ndarray:
        T = R.copy()
        T[:3, 3] = c - R[:3, :3] @ Lt
        return T

    T0 = tcp_for(_loop_target(hook, d_t + standoff, z1))
    T1 = tcp_for(_loop_target(hook, d_t, z1))
    T2 = tcp_for(_loop_target(hook, d_t, z2))
    rep = {"Lt": Lt.tolist(), "d_t": d_t, "z1": z1, "z2": z2, "half": half}
    rep["pre"] = move_joint(ctx, T0, arm_id, max_step=0.03)
    settle(ctx, arm_id, max_steps=9)
    rep["in"] = move_linear(ctx, T1, arm_id, step_m=0.005)
    settle(ctx, arm_id, max_steps=9)
    rep["down"] = move_linear(ctx, T2, arm_id, step_m=0.003)
    settle(ctx, arm_id, max_steps=9)
    got = mat(ctx.tool("robot.get_ee_pose", arm_id=arm_id))
    rep["reached_err_mm"] = float(np.linalg.norm(got[:3, 3] - T2[:3, 3]) * 1000)
    ctx.tool("robot.open_gripper", settle_steps=10, arm_id=arm_id)
    back = T2.copy()
    back[:3, 3] += n_h * retreat
    move_linear(ctx, back, arm_id, step_m=0.01)
    ctx.tool("robot.wait_steps", steps=int(park_wait))
    return {"status": "released", "report": rep}
