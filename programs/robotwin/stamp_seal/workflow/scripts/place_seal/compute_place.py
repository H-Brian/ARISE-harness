"""Place poses: carry the seal so its axis lands on the target centre.

Where the seal sits in the hand: across the jaws (the end pose's +y) the
closing jaws centred it, up to `jaw_center_offset_m` (the seal settles that
far along +y from the reported gripper centre on this hand); along the jaw
faces it kept the offset the vision estimate had from the gripper centre when
the jaws closed. That in-hand offset is carried to the target: for each
candidate wrist yaw (turning the hand about the vertical turns the offset with
it; the pitch stays so the seal stays upright) the gripper centre goes to
target - offset, at the height it had at the grasp plus `release_gap_m` (the
base stood on the table then), and the first hover the planner can reach is
used.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)
TCP_OFFSET = 0.12


class Output(TypedDict):
    above_pose: dict[str, Any]
    place_pose: dict[str, Any]
    offset: list
    tcp_place: list
    yaw_delta_deg: float
    tried: list


def _rot(q: dict[str, float]) -> Rotation:
    return Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]])


def _ee(tcp: np.ndarray, r: Rotation) -> dict[str, Any]:
    p = tcp - TCP_OFFSET * r.apply([1.0, 0.0, 0.0])
    x, y, z, w = r.as_quat()
    return {"position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])},
            "rotation": {"w": float(w), "x": float(x), "y": float(y), "z": float(z)}}


def _feasible(ctx: NodeContext, pose: dict[str, Any], arm_id: int) -> tuple[bool, str]:
    try:
        r = ctx.tool("robot.plan_to_pose", pose=pose, arm_id=int(arm_id))
    except Exception as e:
        return False, repr(e)[:160]
    if isinstance(r, dict):
        for k in ("reachable", "success", "feasible", "ok"):
            if k in r:
                return bool(r[k]), str({k: r[k]})
    return True, str(r)[:160]


def run(ctx: NodeContext, arm_id: int, target_center: dict[str, float], seal_center: dict[str, float],
        tcp_at_grasp: dict[str, Any], release_gap_m: float = 0.004, jaw_center_offset_m: float = 0.001,
        above_m: float = 0.06, yaw_deltas_deg: list | None = None) -> Output:
    yaw_deltas_deg = yaw_deltas_deg or [0.0, 30.0, -30.0, 60.0, -60.0]
    tg = tcp_at_grasp["position"]
    r_g = _rot(tcp_at_grasp["rotation"])
    jaw = r_g.apply([0.0, 1.0, 0.0])
    jaw[2] = 0.0
    jaw /= np.linalg.norm(jaw)
    along = np.array([-jaw[1], jaw[0], 0.0])
    d = np.array([seal_center["x"] - tg["x"], seal_center["y"] - tg["y"], 0.0])
    off = jaw_center_offset_m * jaw + (d @ along) * along
    target = np.array([target_center["x"], target_center["y"], tg["z"] + release_gap_m])
    tried = []
    for dy in yaw_deltas_deg:
        rz = Rotation.from_euler("z", dy, degrees=True)
        r = rz * r_g
        tcp = target - rz.apply(off)
        above = _ee(tcp + [0, 0, above_m], r)
        ok, why = _feasible(ctx, above, arm_id)
        tried.append({"yaw_delta": dy, "ok": ok, "why": why})
        if ok:
            out: Output = {"above_pose": above, "place_pose": _ee(tcp, r),
                           "offset": rz.apply(off).tolist(), "tcp_place": tcp.tolist(),
                           "yaw_delta_deg": float(dy), "tried": tried}
            log.info("place", extra={"data": {"offset": out["offset"], "tcp": tcp.tolist(), "arm": arm_id,
                                              "yaw_delta": dy, "vision_offset": d.tolist()}})
            return out
    raise RuntimeError(f"place: no feasible above-pose over target {np.round(target, 4).tolist()}: {tried}")
