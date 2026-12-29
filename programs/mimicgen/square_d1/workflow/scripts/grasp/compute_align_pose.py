"""Top-down grasp on the nut's handle, jaws closing across the handle's width.

Specialises grasping-direct-ik's refine/compute_align pair for a target whose
pose (handle point + yaw) comes from the footprint fit rather than an OBB:
the rotation is composed by ``robot.grasp_frame``; the hover pose shares that
rotation so the descent is a straight line. Commanded poses are hand poses:
the fingertip centre sits ``tcp_drop_m`` below.

Measured on this hand (wrist image after the first grasps): the jaws travel
perpendicular to the heading ``robot.grasp_frame`` is given, so the nut's own
yaw (or yaw+180) closes them across the handle. Of the two, the one is used whose
wrist pose leaves the cheapest place turn (joint 7 kept in travel, ring away
from the arm, hand within comfortable reach), plus a small cost per degree of
wrist turn now; joint 7 is predicted as
q7 - (heading change - change of the hand's azimuth about the base).
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    grasp_pose: dict[str, Any]
    hover_pose: dict[str, Any]
    close_heading_deg: float
    q7_pred: float


def _rot(q: dict[str, float]) -> Rotation:
    return Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]])


def _wrap(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


Q7_LIMIT = 2.8973


def _best_place_cost(q7_grasp, az_grasp, handle_point, nut_center, nut_yaw_deg, peg_center,
                     q7_margin=0.35, comfort_radius_m=0.76, reach_cost_deg_per_m=2500.0, max_ring_angle_deg=100.0):
    """Cost of the best of the four place turns this grasp would leave (same
    scoring as place_on_peg.compute_place); joint 7 is carried forward."""
    if nut_center is None or peg_center is None:
        return 0.0
    off = np.array([nut_center["x"] - handle_point["x"], nut_center["y"] - handle_point["y"]])
    peg = np.array([peg_center["x"], peg_center["y"]])
    base_turn = -(((nut_yaw_deg + 45.0) % 90.0) - 45.0)
    best = 1e9
    for k in range(4):
        turn = _wrap(base_turn + 90.0 * k)
        a = np.radians(turn)
        off_t = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ off
        hand = peg - off_t
        az = np.degrees(np.arctan2(hand[1], hand[0]))
        q7p = q7_grasp - np.radians(turn - _wrap(az - az_grasp))
        ang = float(np.degrees(np.arccos(np.clip(np.dot(off_t, hand) / (np.linalg.norm(off_t) * np.linalg.norm(hand) + 1e-9), -1, 1))))
        if abs(q7p) > Q7_LIMIT - q7_margin or ang > max_ring_angle_deg:
            continue
        c = abs(turn) + 0.05 * ang + reach_cost_deg_per_m * max(0.0, float(np.linalg.norm(hand)) - comfort_radius_m)
        best = min(best, c)
    return best


def run(
    ctx: NodeContext,
    handle_point: dict[str, float],
    nut_yaw_deg: float,
    table_z: float,
    grip_height_m: float = 0.012,
    tcp_drop_m: float = 0.10,
    hover_m: float = 0.08,
    q7_soft_limit: float = 2.0,
    peg_center: dict[str, float] | None = None,
    peg_top_z: float | None = None,
    peg_keepout_m: float = 0.09,
    nut_center: dict[str, float] | None = None,
) -> Output:
    ee = ctx.tool("robot.get_ee_pose")["pose"]
    joints = ctx.tool("robot.get_joint_state")["joints"]
    q7 = float(joints[6]["position"])
    yref = _rot(ee["rotation"]).apply([0.0, 1.0, 0.0])
    cur_heading = float(np.degrees(np.arctan2(yref[1], yref[0])))
    az_now = np.degrees(np.arctan2(ee["position"]["y"], ee["position"]["x"]))
    az_new = np.degrees(np.arctan2(handle_point["y"], handle_point["x"]))
    cands = []
    for h in (_wrap(nut_yaw_deg), _wrap(nut_yaw_deg + 180.0)):
        q7p = q7 - np.radians(_wrap(h - cur_heading) - _wrap(az_new - az_now))
        place = _best_place_cost(q7p, az_new, handle_point, nut_center, nut_yaw_deg, peg_center)
        cost = abs(_wrap(h - cur_heading)) * 0.2 + place + (1000.0 if abs(q7p) > 2.7 else 0.0)
        cands.append((cost, h, q7p, place))
    cands.sort()
    _, heading, q7p, place_cost = cands[0]
    frame = ctx.tool("robot.grasp_frame", approach={"x": 0.0, "y": 0.0, "z": -1.0}, close_heading_deg=heading)
    rot = dict(frame["rotation"])
    z = float(table_z) + grip_height_m + tcp_drop_m
    grasp = {"position": {"x": float(handle_point["x"]), "y": float(handle_point["y"]), "z": z}, "rotation": rot}
    hover_z = z + hover_m
    if peg_center is not None and peg_top_z is not None:
        # The peg stands taller than the normal hover: if the straight path from
        # the hand to the hover (or the hover itself) passes near it, hover with
        # the fingertips above the peg top instead.
        a = np.array([ee["position"]["x"], ee["position"]["y"]])
        b = np.array([handle_point["x"], handle_point["y"]])
        c = np.array([peg_center["x"], peg_center["y"]])
        ab = b - a
        t = float(np.clip(np.dot(c - a, ab) / max(np.dot(ab, ab), 1e-9), 0.0, 1.0))
        if np.linalg.norm(a + t * ab - c) < peg_keepout_m:
            hover_z = max(hover_z, float(peg_top_z) + 0.03 + tcp_drop_m)
    hover = {"position": {"x": float(handle_point["x"]), "y": float(handle_point["y"]), "z": hover_z}, "rotation": rot}
    log.info("grasp", extra={"data": {"heading": heading, "cur_heading": cur_heading, "q7": q7, "q7_pred": float(q7p),
                                      "cands": [(float(c[0]), float(c[1]), float(c[2])) for c in cands]}})
    return {"grasp_pose": grasp, "hover_pose": hover, "close_heading_deg": heading, "q7_pred": float(q7p)}
