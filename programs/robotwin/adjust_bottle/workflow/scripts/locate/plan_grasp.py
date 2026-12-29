"""Generated from build/ (see build/build.py)."""
from __future__ import annotations
# shared helpers (copied into each script dir by the build)
import numpy as np

def q_wxyz_to_R(w, x, y, z):
    n = (w*w + x*x + y*y + z*z) ** 0.5
    w, x, y, z = w/n, x/n, y/n, z/n
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
        [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
        [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])

def R_to_q_wxyz(R):
    t = np.trace(R)
    if t > 0:
        s = 0.5 / np.sqrt(t + 1.0); w = 0.25 / s
        x = (R[2,1]-R[1,2])*s; y = (R[0,2]-R[2,0])*s; z = (R[1,0]-R[0,1])*s
    elif R[0,0] > R[1,1] and R[0,0] > R[2,2]:
        s = 2.0*np.sqrt(1.0+R[0,0]-R[1,1]-R[2,2]); w = (R[2,1]-R[1,2])/s
        x = 0.25*s; y = (R[0,1]+R[1,0])/s; z = (R[0,2]+R[2,0])/s
    elif R[1,1] > R[2,2]:
        s = 2.0*np.sqrt(1.0+R[1,1]-R[0,0]-R[2,2]); w = (R[0,2]-R[2,0])/s
        x = (R[0,1]+R[1,0])/s; y = 0.25*s; z = (R[1,2]+R[2,1])/s
    else:
        s = 2.0*np.sqrt(1.0+R[2,2]-R[0,0]-R[1,1]); w = (R[1,0]-R[0,1])/s
        x = (R[0,2]+R[2,0])/s; y = (R[1,2]+R[2,1])/s; z = 0.25*s
    q = np.array([w, x, y, z]); q /= np.linalg.norm(q)
    if q[0] < 0: q = -q
    return [float(v) for v in q]

def pose(p, q):
    return {"position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])},
            "rotation": {"w": q[0], "x": q[1], "y": q[2], "z": q[3]}}

def pose_p(d):
    p = d.get("pose", d)["position"]
    return np.array([p["x"], p["y"], p["z"]], float)

import logging
from typing import Any, TypedDict
from gap import NodeContext

logger = logging.getLogger(__name__)

TCP_OFFSET = 0.12   # end pose -> gripper centre along end +x


class Output(TypedDict):
    arm_id: int
    side: str
    pregrasp: dict
    grasp: dict
    lift: list
    carry: list
    grasp_point: list
    base_end: list
    axis_xy: list
    variant: int
    end_tops: list


def _ee_from_tcp(tcp_p, R):
    return np.asarray(tcp_p, float) - TCP_OFFSET * R[:, 0]


def run(ctx: NodeContext, obb: dict, profile: list, length_m: float = 0.25,
        grasp_shift_m: float = 0.02, grasp_dz: float = 0.005, pre_dz: float = 0.10,
        lift_zs: tuple = (0.90, 0.88, 0.86, 0.84), carry_xs: tuple = (0.27, 0.25, 0.23, 0.21),
        carry_ys: tuple = (-0.12, -0.16, -0.08), carry_zs: tuple = (0.98, 1.0, 0.95), table_z: float = 0.74, end_bins: int = 2,
        min_top_diff_m: float = 0.004) -> Output:
    """Grasp plan from the bottle's camera box and its height profile.

    obb / profile come from perceive_by_height (head camera). The profile's
    slices run along the box's long axis (+at_m = +box x axis). The bottle's
    body is taller than its neck, so the taller end is the base; the head
    points to the table centre, so the base end's side picks the arm.
    """
    c = np.array([obb["center"][k] for k in "xyz"], float)
    ext = np.array([obb["extent"][k] for k in "xyz"], float)
    o = obb["orientation"]
    Rb = q_wxyz_to_R(o["w"], o["x"], o["y"], o["z"])
    ax = Rb[:, 0].copy(); ax[2] = 0.0; ax /= np.linalg.norm(ax)
    bins = [p for p in profile if p.get("n_points", 0) >= 3]
    k = max(1, min(int(end_bins), len(bins) // 2))
    lo_top = float(np.mean([p["top_m"] for p in bins[:k]]))
    hi_top = float(np.mean([p["top_m"] for p in bins[-k:]]))
    end_a, end_b = c - ax * ext[0], c + ax * ext[0]
    if abs(hi_top - lo_top) >= min_top_diff_m:
        cue = "profile"
        if lo_top > hi_top:      # the taller (body) end is the base; it sits at -at
            ax = -ax
    else:
        # profile too flat to tell: the base lies nearer the arm's side line (|x| ~0.1),
        # the head reaches further across the centre
        cue = "position"
        if abs(end_a[0]) < abs(end_b[0]):
            ax = -ax
    base_end = c + ax * ext[0]
    side_right = base_end[0] > c[0]      # head points to the centre: base is outward
    arm_id = 1 if side_right else 0
    sgn = 1.0 if side_right else -1.0
    top_z = table_z + 2.0 * ext[2]
    gp = c + grasp_shift_m * ax
    gp[2] = 0.5 * (table_z + top_z) + grasp_dz
    jaw = np.array([-ax[1], ax[0], 0.0])
    ex = np.array([0.0, 0.0, -1.0])
    tried, best = [], None
    for variant, ey in enumerate((jaw, -jaw)):
        R = np.stack([ex, ey, np.cross(ex, ey)], axis=1)
        q = R_to_q_wxyz(R)
        grasp = pose(_ee_from_tcp(gp, R), q)
        pre = pose(_ee_from_tcp(gp + [0, 0, pre_dz], R), q)
        try:
            res = ctx.tool("robot.plan_to_pose", arm_id=arm_id, pose=pre)
        except Exception as e:  # noqa: BLE001
            res = {"error": str(e)}
        ok = isinstance(res, dict) and bool(res.get("reachable", res.get("success", False)))
        tried.append({"variant": variant, "res": res})
        if ok and best is None:
            best = (variant, R, q, grasp, pre)
    if best is None:
        raise RuntimeError(f"no reachable pre-grasp for arm {arm_id} at {gp.round(3).tolist()}: {tried}")
    variant, R, q, grasp, pre = best
    # lift straight up (TCP heights, best first); carry out to the arm's side
    lift = [pose(_ee_from_tcp([gp[0], gp[1], z], R), q) for z in lift_zs]
    carry = [pose(_ee_from_tcp([sgn * x, y, z], R), q)
             for x in carry_xs for z in carry_zs for y in carry_ys]
    logger.info("plan_grasp", extra={"data": {"tried": tried, "center": c.tolist(), "extent": ext.tolist(),
                "axis_to_base": ax.tolist(), "end_tops": [lo_top, hi_top], "cue": cue, "grasp_point": gp.tolist(),
                "base_end": base_end.tolist(), "arm_id": arm_id}})
    return {"arm_id": arm_id, "side": "right" if side_right else "left", "pregrasp": pre, "grasp": grasp,
            "lift": lift, "carry": carry, "grasp_point": gp.tolist(), "base_end": base_end.tolist(),
            "axis_xy": ax[:2].tolist(), "variant": variant, "end_tops": [lo_top, hi_top]}
