"""Carry the held bowl a short way across the table to the chosen free spot and let go of it there.

The bowl is lifted just clear of the low objects, carried level to above the
spot, lowered to just above the table and released; the hand then rises
until the fingertips are clear of the rim."""
from typing import Any, TypedDict
import logging
import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    staged_center: dict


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


def run(ctx: NodeContext, grasp_pose: dict, hand_offset: dict, table_z: float, rotation: dict, spot: dict,
        lift_m: float = 0.03, drop_gap_m: float = 0.006, rise_m: float = 0.08, away_m: float = 0.07) -> Output:
    hang = float(grasp_pose["position"]["z"]) - float(table_z)      # hand height above the bowl's underside
    tz = float(table_z)
    hx, hy = float(spot["x"]) + hand_offset["x"], float(spot["y"]) + hand_offset["y"]
    cur = _pos(_ee(ctx))
    _go(ctx, [cur[0], cur[1], tz + lift_m + hang], rotation, slack=0)
    _go(ctx, [hx, hy, tz + lift_m + hang], rotation, slack=1)
    r, e = _move(ctx, [hx, hy, tz + drop_gap_m + hang], rotation, slack=2, refine=0)
    ctx.tool("robot.open_gripper", settle_steps=4)
    # leave up and away toward the drawer (+x): the next leg turns the hand horizontal, and the turning
    # 20 cm hand must not swing down onto the parked bowl. Rising faster than moving out keeps the inner
    # finger clear of the bowl's far wall.
    _go(ctx, r + np.array([away_m, 0.0, rise_m]), rotation, slack=0)
    log.info("staged", extra={"data": {"spot": [spot["x"], spot["y"]], "reached": r.tolist(), "hang": hang}})
    return {"staged_center": {"x": float(r[0] - hand_offset["x"]), "y": float(r[1] - hand_offset["y"]), "z": tz}}
