"""Right arm: turn the held ring flat, carry it over the open top drawer, lower it inside and let go.

transporting-objects (walled container): approach above the container from the perceived geometry,
straight descent to inside the walls, release, straight retreat. The ring hangs off the pinch on the
+y side of the hand once the fingers point down, so the hand goes r_mid toward -y of the drop centre.
"""
import os
import sys
from typing import Any, TypedDict

import logging
import numpy as np
from gap import NodeContext

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common"))
import gaplib as G  # noqa: E402


class Output(TypedDict):
    route: str
    drop_center: list
    release_pose: dict
    evidence: str


def _tilted(tilt_deg: float, pos: Any) -> np.ndarray:
    t = np.radians(tilt_deg)
    return G.frame((np.sin(t), 0.0, -np.cos(t)), (0, 1, 0), pos)


def _segments(ctx: NodeContext, A: np.ndarray, arm_id: int, step: float, n_seg: int,
              min_z: float | None = None) -> tuple[bool, str]:
    """Move to A along short Cartesian segments (straight line, slerped orientation, optionally kept at
    or above min_z) instead of one long joint-space move, whose joint interpolation can dip the hand into
    the box, or one orientation-locked line, which snaps the wrist to the goal orientation at its start."""
    from scipy.spatial.transform import Rotation, Slerp

    cur = G.ee(ctx, arm_id)
    p0 = cur[:3, 3].copy()
    if min_z is not None:
        p0[2] = max(p0[2], min_z)
    p1 = A[:3, 3]
    sl = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([cur[:3, :3], A[:3, :3]])))
    for k in range(1, n_seg + 1):
        f = k / n_seg
        T = np.eye(4)
        T[:3, :3] = sl([f]).as_matrix()[0]
        T[:3, 3] = p0 + f * (p1 - p0)
        if min_z is not None:
            T[2, 3] = max(T[2, 3], min(min_z, p1[2]))
        if k == n_seg:
            T = A
        ok, why = G.move(ctx, T, arm_id, "joint", step=step, n=10, settle=False)
        if not ok:
            return False, f"segment {k}/{n_seg}: {why}"
    return True, ""


def run(ctx: NodeContext, held: dict, drawer: dict, arm_id: int = 1, release_gap_m: float = 0.022, n_seg: int = 3, transit_step: float = 0.09,
        clear_m: float = 0.02, y_bias_m: float = -0.004, x_bias_m: float = 0.0,
        free_step: float = 0.06, approach_step: float = 0.035, open_settle: int = 8, settle_max: int = 30, lift_tol: float = 0.05) -> Output:
    rm = float(held["r_mid"])
    h = float(held.get("height", 0.024))
    pen = float(held.get("penetration_m", 0.014))
    below_tip = max(0.0, h - pen)          # ring bottom below the fingertips once flat
    inward = np.asarray(drawer["inward"], float)
    side = np.asarray(drawer["side"], float)
    hf = np.array([drawer["housing_front_x"], drawer["box_y"], 0.0])
    front_s = float(drawer["front_s"])
    # exposed interior along the slide: from the panel's inner face (~12 mm) to the housing front
    s_mid = 0.5 * (front_s + 0.012 + 0.0) + x_bias_m
    c = hf + s_mid * inward + y_bias_m * side
    floor_z = float(drawer["floor_z"])
    wall_top = max(float(drawer["wall_top_z"]), float(drawer["panel_top_z"]))
    tcp_xy = c[:2] - rm * np.array([0.0, 1.0])
    rel_z = floor_z + below_tip + release_gap_m
    above_z = wall_top + below_tip + clear_m
    tried = []
    chosen = None
    for tilt in (0.0, 15.0, 25.0, 35.0):
        A = _tilted(tilt, [tcp_xy[0], tcp_xy[1], above_z])
        Rl = _tilted(0.0, [tcp_xy[0], tcp_xy[1], rel_z])
        pa = G.plan(ctx, "joint", A, arm_id, 30)
        if G.plan_ok(pa):
            chosen = (tilt, A, Rl, pa)
            break
        tried.append(f"tilt {tilt:.0f}: {pa.get('reason', '')} {float(pa.get('position_error_m', 0) or 0) * 1000:.0f}mm")
    if chosen is None:
        return {"route": "unreachable", "drop_center": c.tolist(), "release_pose": {},
                "evidence": "no reachable pose above the drawer: " + "; ".join(tried)}
    tilt, A, Rl, pa = chosen
    ok, why = _segments(ctx, A, arm_id, transit_step, n_seg, min_z=above_z)
    path = "segments"
    if not ok:
        path = f"direct ({why})"
        G.execute(ctx, pa, arm_id, free_step)
    w1 = G.wait_still(ctx, arm_id, tol_m=0.001, tol_deg=0.5, max_steps=settle_max)
    ok, why = G.move(ctx, Rl, arm_id, "joint", step=approach_step, n=12, settle=False)
    if not ok:
        # keep the transit tilt for the descent
        Rl = _tilted(tilt, Rl[:3, 3])
        ok, why = G.move(ctx, Rl, arm_id, "joint", step=approach_step, n=12, settle=False)
        if not ok:
            return {"route": "unreachable", "drop_center": c.tolist(), "release_pose": {},
                    "evidence": f"descent into the drawer: {why}"}
    w2 = G.wait_still(ctx, arm_id, max_steps=settle_max)
    got = G.ee(ctx, arm_id)
    logging.getLogger(__name__).info("waits", extra={"data": {"w1": w1, "w2": w2, "err": [round(x, 4) for x in G.pose_error(got, Rl)]}})
    ctx.tool("robot.open_gripper", arm_id=arm_id, settle_steps=open_settle)
    # up out of the drawer; the top-down pose may not be reachable high up, so tilt if needed
    lifted = False
    for tilt_up in dict.fromkeys((tilt, 0.0, 15.0, 25.0, 35.0)):
        up = _tilted(tilt_up, [got[0, 3], got[1, 3], above_z])
        ok, why = G.move(ctx, up, arm_id, "joint", step=free_step, n=10, settle=False, tol=lift_tol)
        if ok:
            lifted = True
            break
    now = G.ee(ctx, arm_id)
    if not lifted or now[2, 3] < wall_top + 0.02:
        return {"route": "blocked", "drop_center": c.tolist(), "release_pose": G.pose(got),
                "evidence": f"released but could not lift the hand out of the drawer (z {now[2, 3]:.3f})"}
    return {"route": "placed", "drop_center": c.tolist(), "release_pose": G.pose(got),
            "evidence": f"released at {np.round(got[:3, 3], 3).tolist()} (transit tilt {tilt:.0f} deg, {path}), "
                        f"drop centre {np.round(c, 3).tolist()}, floor z {floor_z:.3f}"}
