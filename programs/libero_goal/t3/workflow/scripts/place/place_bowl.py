"""Carry the held bowl from its parking spot into the open drawer and release it just above the drawer floor.

Lift straight up until the bowl's underside clears the drawer front, cross
to above the drawer interior (hand offset from the bowl axis kept as
grasped), lower until the bowl is just above the floor - but no lower than lets the
opening outer finger pass over the drawer front panel - open the jaws and
rise."""
from typing import Any, TypedDict
import logging
import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    release_pose: dict
    bowl_drop_center: dict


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


def run(ctx: NodeContext, target_x: float, target_y: float, floor_z: float, cabinet_top_z: float,
        grasp_pose: dict, hand_offset: dict, support_z: float, rotation: dict,
        carry_clear_m: float = 0.07, drop_gap_m: float = 0.012, panel_below_top_m: float = 0.006,
        finger_clear_m: float = 0.004, rise_m: float = 0.05) -> Output:
    hang = float(grasp_pose["position"]["z"]) - float(support_z)      # hand height above the bowl's underside
    cur = _pos(_ee(ctx))
    carry_z = float(cabinet_top_z) - panel_below_top_m + carry_clear_m + hang
    hx, hy = float(target_x) + hand_offset["x"], float(target_y) + hand_offset["y"]
    # lift until the bowl's underside clears the open drawer's front panel with room for the tilt of a
    # bowl hanging from one side of its rim (its far side hangs a few centimetres low), then cross over
    _go(ctx, [min(cur[0] + 0.02, 0.52), cur[1], carry_z], rotation, slack=0)
    _go(ctx, [hx, hy, carry_z], rotation, slack=1)
    # lower the held bowl well into the drawer (a bowl held by its rim hangs tilted, so its base sits
    # higher than the hand height alone says); the region test is met on the way down
    bottom = float(floor_z) + drop_gap_m
    down = np.array([hx, hy, bottom + hang])
    r, e = _move(ctx, down, rotation, slack=6, refine=0)
    ctx.tool("robot.open_gripper", settle_steps=4)
    _go(ctx, r + np.array([0, 0, rise_m]), rotation, slack=0)
    log.info("place", extra={"data": {"down": down.tolist(), "reached": r.tolist(), "hang": hang}})
    return {"release_pose": _pose(r, rotation),
            "bowl_drop_center": {"x": float(r[0] - hand_offset["x"]), "y": float(r[1] - hand_offset["y"]),
                                 "z": float(r[2] - hang)}}
