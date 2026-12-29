"""Reach a pose and verify it, correcting the servo's steady-state offset
(adapted grasping-direct-ik execute_grasp_align).

The OSC servo stops ~5-10 mm short of far targets (gravity / posture), which
is a large error against a 2.6 mm bowl wall. After each leg the live hand pose
is compared with the wanted one; while the miss exceeds ``tol_m`` the next leg
is commanded past the target by the measured miss (a calibrated Cartesian
correction), at most ``max_corrections`` times.
"""
import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    final_pose: dict
    position_error_m: float
    corrections: int


def _p(pose: dict) -> np.ndarray:
    return np.array([pose["position"][k] for k in ("x", "y", "z")], dtype=float)


def _leg(ctx: NodeContext, pose: dict, ik: bool, notes: list, tol: float = 0.0) -> None:
    # A leg that stalls near the reach limit is not fatal here: the miss is
    # measured below and either corrected or reported.
    try:
        if ik:
            ctx.tool("robot.go_to_pose", pose=pose, tolerance=float(tol), max_steps=60)
        else:
            ctx.tool("robot.go_to_pose_cartesian", pose=pose)
    except Exception as exc:  # noqa: BLE001
        notes.append(str(exc)[:160])


def run(ctx: NodeContext, pose: dict, tol_m: float = 0.003, max_corrections: int = 2,
        first_leg: str = "cartesian", correct_z: bool = True, settle_steps: int = 3,
        fail_m: float = 0.012, ik_tolerance: float = 0.0) -> Output:
    want = _p(pose)
    notes: list = []
    _leg(ctx, pose, first_leg == "ik", notes, ik_tolerance)
    # The servo ends a leg still moving; with zero-delta actions the hand
    # coasts on (measured ~5-10 mm during the jaw close), so let it settle
    # before reading where it is.
    if settle_steps > 0:
        ctx.tool("robot.wait_steps", steps=int(settle_steps))
    cmd = want.copy()
    got = _p(ctx.tool("robot.get_ee_pose")["pose"])
    err = want - got
    if not correct_z:
        err[2] = 0.0
    n = 0
    hist = [float(np.linalg.norm(err))]
    # A stalled leg is a reach limit, not an offset: pushing past it only
    # stalls again (measured: 4 mm -> 10 mm), so corrections are for clean legs.
    # in the tilted (IK) mode the miss is at the reach limit: corrections only stall
    while np.linalg.norm(err) > tol_m and n < max_corrections and not notes and first_leg != "ik":
        cmd = cmd + err
        leg: dict[str, Any] = {"position": {"x": float(cmd[0]), "y": float(cmd[1]), "z": float(cmd[2])},
                               "rotation": pose["rotation"]}
        _leg(ctx, leg, first_leg == "ik", notes, min(ik_tolerance, 0.003) if ik_tolerance > 0 else 0.0)
        if settle_steps > 0:
            ctx.tool("robot.wait_steps", steps=int(settle_steps))
        got = _p(ctx.tool("robot.get_ee_pose")["pose"])
        err = want - got
        if not correct_z:
            err[2] = 0.0
        n += 1
        hist.append(float(np.linalg.norm(err)))
    final = ctx.tool("robot.get_ee_pose")["pose"]
    log.info("align", extra={"data": {"errors_m": hist, "want": want.tolist(), "got": got.tolist(), "notes": notes}})
    if float(np.linalg.norm(want - got)) > fail_m:
        raise RuntimeError(f"UNREACHED: pose miss {np.linalg.norm(want - got):.4f} m after {n} corrections "
                           f"(want {want.round(4).tolist()}, got {got.round(4).tolist()}); {notes}")
    return {"final_pose": final, "position_error_m": float(np.linalg.norm(want - got)), "corrections": n}
