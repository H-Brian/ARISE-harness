"""Hand poses that put the held nut's ring over the peg, turned square to it.

The ring centre's offset from the hand is where the footprint fit put the ring
relative to the hand pose reached at the grasp. The nut only has to end up
square to the peg (the peg's sides are the world axes in this task), so there
are four turns 90 deg apart; each moves the hand to a different side of the
ring. Preferred: the turn that keeps wrist joint 7 inside its travel
(predicted as q7 - (turn - change of the hand's azimuth about the base)) and
puts the hand nearest the robot - the ring then lies on the far side from the
arm, in clear view of the scene cameras, and the arm reaches less far.
Heights: above = nut bottom clear of the peg top; engage/release = nut bottom
below the peg top.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)

Q7_LIMIT = 2.8973


class Output(TypedDict):
    above_pose: dict[str, Any]
    engage_pose: dict[str, Any]
    release_pose: dict[str, Any]
    turn_deg: float
    expected_offset: list[float]
    expected_yaw_deg: float
    half_turn_pose: dict[str, Any]
    q7_pred: float
    options: list


def _rot(q: dict[str, float]) -> Rotation:
    return Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]])


def _q(r: Rotation) -> dict[str, float]:
    x, y, z, w = r.as_quat()
    return {"x": float(x), "y": float(y), "z": float(z), "w": float(w)}


def _wrap(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def run(
    ctx: NodeContext,
    grasp_ee: dict[str, Any],
    nut_center: dict[str, float],
    nut_yaw_deg: float,
    peg_center: dict[str, float],
    peg_top_z: float,
    tcp_drop_m: float = 0.10,
    carry_clear_m: float = 0.04,
    engage_depth_m: float = 0.015,
    release_depth_m: float = 0.035,
    q7_margin: float = 0.35,
    turn_cost_m_per_deg: float = 0.0006,
    max_ring_angle_deg: float = 100.0,
    max_turn_deg: float = 180.0,
    comfort_radius_m: float = 0.76,
    reach_cost_deg_per_m: float = 2500.0,
) -> Output:
    now = ctx.tool("robot.get_ee_pose")["pose"]
    joints = ctx.tool("robot.get_joint_state")["joints"]
    q7 = float(joints[6]["position"])
    g = grasp_ee["position"]
    off = np.array([nut_center["x"] - g["x"], nut_center["y"] - g["y"]])
    peg = np.array([peg_center["x"], peg_center["y"]])
    base_turn = -(((nut_yaw_deg + 45.0) % 90.0) - 45.0)
    az_now = np.degrees(np.arctan2(now["position"]["y"], now["position"]["x"]))
    opts = []
    for k in range(4):
        turn = _wrap(base_turn + 90.0 * k)
        a = np.radians(turn)
        rz = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        off_t = rz @ off
        hand_xy = peg - off_t
        az_new = np.degrees(np.arctan2(hand_xy[1], hand_xy[0]))
        q7p = q7 - np.radians(turn - _wrap(az_new - az_now))
        ok = abs(q7p) <= Q7_LIMIT - q7_margin
        opts.append({"turn": float(turn), "hand_xy": hand_xy.tolist(), "off_t": off_t.tolist(), "q7_pred": float(q7p),
                     "ok": bool(ok), "radius": float(np.linalg.norm(hand_xy))})
    for o in opts:
        h = np.array(o["hand_xy"]); r = np.array(o["off_t"])
        o["ring_vs_radial_deg"] = float(np.degrees(np.arccos(np.clip(np.dot(r, h) / (np.linalg.norm(r) * np.linalg.norm(h) + 1e-9), -1, 1))))
    # ring not on the arm's side (the arm would hide it from the scene cameras),
    # wrist turn small enough that the OSC servo completes it in place
    good = [o for o in opts if o["ok"] and o["ring_vs_radial_deg"] <= max_ring_angle_deg and abs(o["turn"]) <= max_turn_deg]
    if good:
        # degrees of wrist turn, plus a penalty for reaching beyond comfort_radius
        # (past ~0.76 m the arm sags short of a pose at carry height)
        pick = min(good, key=lambda o: abs(o["turn"]) + 0.05 * o["ring_vs_radial_deg"]
                   + reach_cost_deg_per_m * max(0.0, o["radius"] - comfort_radius_m))
    else:
        feasible = [o for o in opts if o["ok"]] or opts
        pick = min(feasible, key=lambda o: o["radius"] + turn_cost_m_per_deg * abs(o["turn"]) + (0.0 if o["ok"] else 1.0))
    turn = pick["turn"]
    hand_xy = np.array(pick["hand_xy"])
    rot = Rotation.from_euler("z", turn, degrees=True) * _rot(grasp_ee["rotation"])
    half = Rotation.from_euler("z", turn / 2.0, degrees=True) * _rot(grasp_ee["rotation"])

    def pose(nut_bottom_z: float) -> dict[str, Any]:
        # grasped at mid-thickness: nut bottom ~0.01 below the fingertip centre
        return {"position": {"x": float(hand_xy[0]), "y": float(hand_xy[1]), "z": float(nut_bottom_z + 0.01 + tcp_drop_m)}, "rotation": _q(rot)}

    log.info("place", extra={"data": {"pick": pick, "q7": q7, "options": opts}})
    return {
        "above_pose": pose(peg_top_z + carry_clear_m),
        "engage_pose": pose(peg_top_z - engage_depth_m),
        "release_pose": pose(peg_top_z - release_depth_m),
        "turn_deg": float(turn),
        "half_turn_pose": {"position": dict(now["position"]), "rotation": _q(half)},
        "expected_offset": pick["off_t"],
        "expected_yaw_deg": float(nut_yaw_deg + turn),
        "q7_pred": pick["q7_pred"],
        "options": opts,
    }
