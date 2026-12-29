"""Right arm: push the top drawer closed with the closed fingertips on its front panel.

The hand is pitched forward (fingers down and toward the box) so the fingers' backs stay clear of the
housing above the drawer; it drops in front of the panel, then pushes along the slide with
robot.move_cartesian_until_contact to just past the closed position, and backs off.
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
    push_end: dict
    evidence: str


def _push_frame(inward: np.ndarray, tilt_deg: float, pos: Any) -> np.ndarray:
    t = np.radians(tilt_deg)
    z = np.sin(t) * inward + np.array([0.0, 0.0, -np.cos(t)])
    yax = np.array([-inward[1], inward[0], 0.0])
    return G.frame(z, yax, pos)


def run(ctx: NodeContext, drawer: dict, arm_id: int = 1, tilt_deg: float = 45.0, push_above_floor_m: float = 0.022,
        start_back_m: float = 0.03, overshoot_m: float = 0.008, tip_half_m: float = 0.006, back_off_m: float = 0.015,
        free_step: float = 0.10, push_step: float = 0.02) -> Output:
    inward = np.asarray(drawer["inward"], float)
    hf = np.array([drawer["housing_front_x"], drawer["box_y"], 0.0])
    front_s = float(drawer["front_s"])
    push_z = float(drawer["floor_z"]) + push_above_floor_m
    above_z = max(float(drawer["panel_top_z"]), float(drawer["wall_top_z"])) + 0.035
    ctx.tool("robot.close_gripper", arm_id=arm_id, settle_steps=2)
    start = hf + (front_s - start_back_m - tip_half_m) * inward
    end = hf + (0.005 + overshoot_m - tip_half_m) * inward
    tried = []
    for tilt in (tilt_deg, tilt_deg - 15.0, tilt_deg + 10.0):
        P0 = _push_frame(inward, tilt, [start[0], start[1], above_z])
        P1 = _push_frame(inward, tilt, [start[0], start[1], push_z])
        P2 = _push_frame(inward, tilt, [end[0], end[1], push_z])
        ok, why = G.move(ctx, P0, arm_id, "joint", step=free_step, n=30)
        if not ok:
            tried.append(f"tilt {tilt:.0f} above: {why}")
            continue
        ok, why = G.move(ctx, P1, arm_id, "linear", step=free_step, n=10)
        if not ok:
            tried.append(f"tilt {tilt:.0f} drop: {why}")
            continue
        r = ctx.tool("robot.move_cartesian_until_contact", pose=G.pose(P2), arm_id=arm_id)
        got = G.ee(ctx, arm_id)
        s_end = float((got[:3, 3] - hf) @ inward)
        back = got.copy()
        back[:3, 3] -= back_off_m * inward
        G.move(ctx, back, arm_id, "linear", step=free_step, n=6, settle=False)
        return {"route": "pushed", "push_end": G.pose(got),
                "evidence": f"pushed at tilt {tilt:.0f}: tip reached {s_end * 1000:.1f} mm past the housing front "
                            f"(target {(0.005 + overshoot_m - tip_half_m) * 1000:.1f}); contact tool: "
                            f"{str(r)[:200]}"}
    return {"route": "unreachable", "push_end": {}, "evidence": "; ".join(tried)}
