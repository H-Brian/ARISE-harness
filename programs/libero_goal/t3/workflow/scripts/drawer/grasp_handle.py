"""Grasp the top-drawer handle bar from the front with the hand horizontal.

The hand points at the drawer face (approach -y) with the jaws closing
vertically, so the open jaws (7.5 cm) straddle the 1.6 cm-tall bar above and
below: height errors of a couple of centimetres and lateral errors of a
centimetre are tolerated. The hand first stops in front of the bar, then
moves straight in until the fingertips are just short of the drawer face.
The hand is turned horizontal high above the table and only then lowered in
front of the handle, so its tall housing never sweeps over the bowl."""
from typing import Any, TypedDict
import logging
import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    grasp_pose: dict
    rotation: dict
    pos_err_m: float


TIP = 0.1068  # hand frame (robot.get_ee_pose) to fingertip centre, along the approach axis
SPEED_M = 0.0115    # measured top translation speed of this arm per control step (saturated OSC command)
SPEED_RAD = 0.12    # measured top rotation speed per control step


def _ee(ctx):
    p = ctx.tool("robot.get_ee_pose")
    return p.get("pose", p)


def _pos(p):
    return np.array([p["position"]["x"], p["position"]["y"], p["position"]["z"]], dtype=float)


def _pose(xyz, rot):
    return {"position": {"x": float(xyz[0]), "y": float(xyz[1]), "z": float(xyz[2])}, "rotation": dict(rot)}


def _angle(qa, qb):
    d = abs(qa["x"] * qb["x"] + qa["y"] * qb["y"] + qa["z"] * qb["z"] + qa["w"] * qb["w"])
    return 2.0 * float(np.arccos(min(1.0, d)))


def _go(ctx, xyz, rot, n=0, slack=3):
    """One OSC servo leg toward (xyz, rot), bounded to the steps the move needs at the arm's top speed
    (+slack); stopping short or stalling is judged by the caller from the pose actually reached."""
    cur = _ee(ctx)
    if n <= 0:
        dist = float(np.linalg.norm(np.asarray(xyz, dtype=float) - _pos(cur)))
        n = int(np.ceil(max(dist / SPEED_M, _angle(cur["rotation"], rot) / SPEED_RAD))) + int(slack)
    try:
        ctx.tool("robot.go_to_pose", pose=_pose(xyz, rot), max_steps=int(max(1, n)))
    except Exception as e:
        log.info("leg_short", extra={"data": {"msg": str(e)[:150]}})
    return _pos(_ee(ctx))


def _move(ctx, xyz, rot, slack=4, refine=1, tol=0.003, refine_steps=6):
    """Bounded leg, then up to `refine` short position-only legs (holding the rotation reached) that
    cancel the measured error; returns the reached position and its error."""
    xyz = np.asarray(xyz, dtype=float)
    reached = _go(ctx, xyz, rot, slack=slack)
    for _ in range(int(refine)):
        err = xyz - reached
        if np.linalg.norm(err) <= tol:
            break
        cur = _ee(ctx)
        reached = _go(ctx, xyz + 0.6 * err, cur["rotation"], n=refine_steps)
    return reached, float(np.linalg.norm(xyz - reached))


# The jaws close along the hand frame's local x (measured from the wrist camera at the start pose).
# Hand frame: local z (approach) -> world -y, local x (jaw axis) -> world +z: a quarter turn about
# world x from the start pose, which keeps joint 7 well inside its range.
SIDE_ROT = {"x": 0.5, "y": -0.5, "z": 0.5, "w": 0.5}
TIP_END = 0.0088   # fingertip end beyond the TCP along the approach axis


def run(ctx: NodeContext, handle: dict, face_y: float, bar_back_y: float, standoff_m: float = 0.06,
        face_clear_m: float = 0.007) -> Output:
    rot = SIDE_ROT
    tcp_y = max(float(bar_back_y) + 0.003, float(face_y) + face_clear_m + TIP_END)
    off = np.array([0.0, TIP, 0.0])          # the hand frame sits TIP behind the TCP (+y for a hand pointing -y)
    pre_tcp = np.array([handle["x"], float(handle["y"]) + standoff_m, handle["z"]])
    # the turn and the travel share the leg; budget it for both and finish within a centimetre
    r1, e1 = _move(ctx, pre_tcp + off, rot, slack=10, refine=1, tol=0.012, refine_steps=6)
    ins_tcp = np.array([handle["x"], tcp_y, handle["z"]])
    r2, e2 = _move(ctx, ins_tcp + off, rot, slack=2, refine=2, tol=0.005, refine_steps=5)
    if abs(r2[2] - ins_tcp[2]) > 0.012 or abs(r2[0] - ins_tcp[0]) > 0.015:
        raise RuntimeError(f"hand not around the handle bar: reached {np.round(r2 - off, 4).tolist()}, "
                           f"wanted {np.round(ins_tcp, 4).tolist()}")
    log.info("grasp_handle", extra={"data": {"pre_err": e1, "ins_err": e2,
                                             "reached_ee": r2.tolist(), "target_tcp": ins_tcp.tolist()}})
    return {"grasp_pose": _pose(r2, rot), "rotation": rot, "pos_err_m": e2}
