"""Pull the gripped handle straight out along +y, let go and back off along +y."""
from typing import Any, TypedDict
import logging
import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    pulled_m: float
    ee_after: dict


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


def run(ctx: NodeContext, rotation: dict, pull_m: float = 0.165, overshoot_m: float = 0.02) -> Output:
    p0 = _pos(_ee(ctx))
    # aim a little past the drawer's travel so the pull runs at full speed, bounded to the steps it needs
    _go(ctx, p0 + np.array([0.0, pull_m + overshoot_m, 0.0]), rotation, n=int(np.ceil(pull_m / SPEED_M)) + 5)
    p1 = _pos(_ee(ctx))
    ctx.tool("robot.open_gripper", settle_steps=3)
    pulled = float(p1[1] - p0[1])
    log.info("pull", extra={"data": {"pulled_m": pulled, "p0": p0.tolist(), "p1": p1.tolist()}})
    return {"pulled_m": pulled, "ee_after": _pose(p1, rotation)}
