"""Grasp frame from the peg's measured axis (picking-objects-by-axis, specialised to a bar lying flat on a table):
straight top-down, jaws closing across the bar's width (tool x on this hand), the bar along tool y.

Which way the head points in the hand matters: the wrist camera sits ~47 mm ahead of the TCP along tool -y and
would hit the box face if it leads, so the head is put along tool +y (camera trailing) whenever the wrist can
reach both the grasp heading and the insertion heading that way; otherwise the head goes along -y and the bar is
gripped further back so the camera stays clear of the face. The wrist's reachable headings for a hand pointing
down follow from joint 7 (yaw = yaw_at_j7_zero - j7, j7 within +-166 deg)."""
import os
import sys
from typing import Any, TypedDict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pegvision as pv  # noqa: E402
from gap import NodeContext  # noqa: E402


class Output(TypedDict):
    route: str
    grasp_pose: dict
    pregrasp_pose: dict
    grasp_yaw: float
    insert_yaw: float
    head_sign: float
    grasp_back_m: float
    evidence: str


def _rep(angle: float, lo: float, hi: float) -> float | None:
    """The representation of ``angle`` (+ k 2pi) inside [lo, hi], nearest the middle; None if none."""
    best = None
    mid = 0.5 * (lo + hi)
    for k in range(-3, 4):
        a = angle + 2 * np.pi * k
        if lo <= a <= hi and (best is None or abs(a - mid) < abs(best - mid)):
            best = a
    return best


def run(ctx: NodeContext, peg_center: Any, peg_axis: Any, peg_half_width: float, hole_axis: Any,
        grasp_back_trailing_m: float = 0.045, grasp_back_leading_m: float = 0.065, tcp_reach_m: float = 0.107,
        min_grasp_z: float = 0.020, grasp_z_bias_m: float = 0.004, pregrasp_up_m: float = 0.10,
        yaw_at_j7_zero_deg: float = -135.0, j7_limit_deg: float = 166.0, j7_margin_deg: float = 14.0) -> Output:
    c = pv.vec(peg_center)
    a = pv.vec(peg_axis)
    a[2] = 0.0
    a /= np.linalg.norm(a)
    ah = pv.vec(hole_axis)
    ah[2] = 0.0
    ah /= np.linalg.norm(ah)
    phi_p = float(np.arctan2(a[1], a[0]))
    phi_h = float(np.arctan2(ah[1], ah[0]))
    y0 = np.radians(yaw_at_j7_zero_deg)
    span = np.radians(j7_limit_deg - j7_margin_deg)
    lo, hi = y0 - span, y0 + span
    choice = None
    notes = []
    for sign in (1.0, -1.0):                       # +1: head along tool +y (camera trailing) - preferred
        base_g = phi_p if sign > 0 else phi_p + np.pi
        base_i = phi_h if sign > 0 else phi_h + np.pi
        g = _rep(base_g, lo, hi)
        if g is None:
            notes.append(f"head {'+' if sign > 0 else '-'}y: grasp heading out of the wrist's range")
            continue
        i = None
        for k in range(-2, 3):                     # the insertion heading reached from g by the short way
            cand = base_i + 2 * np.pi * k
            if abs(cand - g) <= np.pi and lo <= cand <= hi:
                i = cand
        if i is None:
            notes.append(f"head {'+' if sign > 0 else '-'}y: insertion heading out of range from the grasp")
            continue
        choice = (sign, g, i)
        break
    if choice is None:
        raise RuntimeError("unreachable: " + "; ".join(notes))
    sign, yg, yi = choice
    s = grasp_back_trailing_m if sign > 0 else grasp_back_leading_m
    g = c - s * a
    r = float(peg_half_width)
    g[2] = max(r, min_grasp_z) + grasp_z_bias_m
    T = np.eye(4)
    T[:3, :3] = pv.topdown_rot(yg)
    T[:3, 3] = g + np.array([0.0, 0.0, tcp_reach_m])      # public TCP sits tcp_reach_m above the pad centre
    P = T.copy()
    P[2, 3] += pregrasp_up_m
    return {"route": "planned", "grasp_pose": pv.pose_dict(T), "pregrasp_pose": pv.pose_dict(P),
            "grasp_yaw": float(yg), "insert_yaw": float(yi), "head_sign": sign, "grasp_back_m": s,
            "evidence": f"grasp {np.round(g, 4).tolist()} yaw {np.degrees(yg):.1f} deg (j7 ~ "
                        f"{np.degrees(y0 - yg):.0f}); insertion yaw {np.degrees(yi):.1f} deg; head along "
                        f"{'+' if sign > 0 else '-'}y of the hand, gripped {s * 1000:.0f} mm behind the centre"
                        + (f" ({'; '.join(notes)})" if notes else "")}
