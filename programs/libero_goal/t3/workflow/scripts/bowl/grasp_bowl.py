"""Lower the open jaws over the bowl's near (+y) rim, straddling the rim wall, fingertips below the lip."""
from typing import Any, TypedDict
import logging
import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    grasp_pose: dict
    rotation: dict
    hand_offset: dict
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


def _slerp(qa: dict, qb: dict, t: float) -> dict:
    from scipy.spatial.transform import Rotation, Slerp
    r = Rotation.from_quat([[qa["x"], qa["y"], qa["z"], qa["w"]], [qb["x"], qb["y"], qb["z"], qb["w"]]])
    x, y, z, w = Slerp([0.0, 1.0], r)([t]).as_quat()[0]
    return {"x": float(x), "y": float(y), "z": float(z), "w": float(w)}


def run(ctx: NodeContext, bowl_center: dict, rim_z: float, radius: float, wall_inset_m: float = 0.005,
        rim_angle_deg: float = 0.0,
        tip_below_rim_m: float = 0.015, approach_above_m: float = 0.03, back_off_m: float = 0.04,
        rise_m: float = 0.03) -> Output:
    # top-down, jaws (hand-frame local x) closing along world y: the start pose's rotation, levelled
    rot = {"x": 0.7071067811865476, "y": -0.7071067811865476, "z": 0.0, "w": 0.0}
    ry = float(radius) - wall_inset_m
    a = np.radians(float(rim_angle_deg))      # rim point measured from +y toward -x; the jaw yaws with it
    gx, gy = float(bowl_center["x"]) - ry * np.sin(a), float(bowl_center["y"]) + ry * np.cos(a)
    if abs(a) > 1e-6:
        from scipy.spatial.transform import Rotation
        q0 = Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]])
        x_, y_, z_, w_ = (Rotation.from_euler("z", a) * q0).as_quat()
        rot = {"x": float(x_), "y": float(y_), "z": float(z_), "w": float(w_)}
    above = np.array([gx, gy, rim_z + approach_above_m + TIP])
    cur_pose = _ee(ctx)
    cur = _pos(cur_pose)
    q = cur_pose["rotation"]
    turn = np.degrees(_angle(q, rot))
    if turn > 30.0:
        # coming from the drawer handle with the hand horizontal: back off the handle and turn the hand
        # down where it is - the space below and behind the hand there is free - then come in over the bowl
        _go(ctx, [cur[0], cur[1] + back_off_m, cur[2] + rise_m], q, slack=0)
        _move(ctx, [cur[0], cur[1] + back_off_m, cur[2] + rise_m], rot, slack=4, refine=0)
        # the top-down hand is 20 cm long along y: keep its -y end in front of the open drawer's handle
        # until it has cleared the drawer's width, then come over the bowl
        _go(ctx, [min(gx + 0.03, 0.545), max(float(_pos(_ee(ctx))[1]), 0.15, gy + 0.03), above[2]], rot, slack=0)
        _go(ctx, above, rot, slack=0)
    # first grasp (from the start pose, high above the bowl): straight in to the rim - the inner finger
    # crosses the rim well above it and the outer finger stays outside the bowl
    down = np.array([gx, gy, rim_z - tip_below_rim_m + TIP])
    r2, e2 = _move(ctx, down, rot, slack=3, refine=1, tol=0.005, refine_steps=4)
    log.info("grasp_bowl", extra={"data": {"err": e2, "reached": r2.tolist(), "target": down.tolist(), "turn_deg": turn}})
    return {"grasp_pose": _pose(r2, rot), "rotation": rot,
            "hand_offset": {"x": float(r2[0] - bowl_center["x"]), "y": float(r2[1] - bowl_center["y"]), "z": 0.0},
            "pos_err_m": e2}
