"""Plan a low push that moves the cream-cheese box out of the plate's goal footprint.

The flat box (~8 x 4 x 1.9 cm, long axis along x) lies between the plate and the stove-front goal; the plate
(r ~0.069 m) parked on the goal would overlap it. If the box reaches into the
goal disc (plus a margin) the gripper comes down on the -y side of the
box (between plate and box) and pushes it with the closed jaws in +y, 6 mm above the table, until
its -y face clears the goal disc.
"""
from typing import Any, TypedDict
import logging
import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)

EE_TO_TIP = 0.1143     # reported TCP pose -> bottom of the closed fingertips (measured: stall on the plate floor)
FINGER_HALF = 0.010    # half thickness of a fingertip along the push direction
PLATE_R = 0.069


class Output(TypedDict):
    route: str
    hover_pose: dict
    down_pose: dict
    push_pose: dict
    lift_pose: dict
    push_m: float


def _pose(x, y, z, rot):
    return {"position": {"x": float(x), "y": float(y), "z": float(z)}, "rotation": dict(rot)}


def run(ctx: NodeContext, arms: Any = None, yaw_deg: float = 0.0, down_raise_m: float = 0.008, cheese_found: bool = False, cheese_extent: Any = None,
        target_xy: Any = None, plate_center: Any = None, bowl_found: bool = False,
        bowl_center: Any = None, table_z: float = -0.012, clearance_m: float = 0.02,
        push_height_m: float = 0.005, overshoot_m: float = 0.0) -> Output:
    rot = dict(arms[0]["ee_pose"]["rotation"])
    if yaw_deg:
        # already turn the hand to the yaw the plate drag uses, so the later approach is a pure translation
        from scipy.spatial.transform import Rotation
        q = (Rotation.from_euler("z", np.radians(yaw_deg)) * Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]])).as_quat()
        rot = {"x": float(q[0]), "y": float(q[1]), "z": float(q[2]), "w": float(q[3])}
    lo_x, lo_y, hi_x, hi_y = [float(v) for v in (cheese_extent or [0, 0, 0, 0])]
    cx = 0.5 * (lo_x + hi_x)
    t = np.array(target_xy, dtype=float)
    q = np.clip(t, [lo_x, lo_y], [hi_x, hi_y])
    dist = float(np.linalg.norm(t - q))
    need = bool(cheese_found and dist < PLATE_R + clearance_m)
    goal_hi_y = float(t[1]) + PLATE_R + clearance_m   # box -y face must end beyond this
    # Come down beside the box's -y face where (a) the fingertips clear the plate lip and (b) the hand
    # clears the bowl rim; among such points prefer the one nearest the box centre (straight push).
    def score(x):
        sy = lo_y - FINGER_HALF - 0.012
        m_lip = 1.0
        if plate_center is not None:
            dx = abs(x - float(plate_center[0]))
            lip_y = float(plate_center[1]) + np.sqrt(max(0.0, 0.09 ** 2 - dx ** 2)) if dx < 0.09 else -1.0
            sy = max(sy, lip_y + FINGER_HALF)
            m_lip = (lo_y - 0.002) - (sy + FINGER_HALF)       # room left before the box face
        m_bowl = 1.0
        if bowl_found and bowl_center is not None:
            m_bowl = float(np.hypot(x - bowl_center[0], sy - bowl_center[1])) - (0.055 + 0.035)
        return min(m_lip, m_bowl), sy
    best = None
    for cand in np.arange(lo_x + 0.012, hi_x - 0.012 + 1e-9, 0.004):
        m, sy = score(cand)
        key = (m >= 0.0, -abs(cand - cx) if m >= 0.0 else m)
        if best is None or key > best[0]:
            best = (key, float(cand), float(sy), m)
    cx_push, start_y = best[1], best[2]
    log.info("push_point", extra={"data": {"x": cx_push, "y": start_y, "margin": best[3]}})
    cx = cx_push
    end_y = goal_hi_y - FINGER_HALF + overshoot_m
    hz = table_z + 0.09 + EE_TO_TIP
    dz = table_z + push_height_m + EE_TO_TIP
    out: Output = {
        "route": "push" if need else "skip",
        "hover_pose": _pose(cx, start_y, hz, rot),
        "down_pose": _pose(cx, start_y, dz + down_raise_m, rot),   # reachable without touching; the push lowers
        "push_pose": _pose(cx, end_y, dz, rot),
        "lift_pose": _pose(cx, end_y, hz, rot),
        "push_m": float(max(0.0, goal_hi_y - lo_y)),
    }
    log.info("cheese_push", extra={"data": {"route": out["route"], "push_m": out["push_m"], "dist": dist,
                                            "box": [lo_x, lo_y, hi_x, hi_y]}})
    return out
