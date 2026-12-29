"""Carry the bottle over the pad and lower it to the drop pose, checking the pose reached.

Near the edge of the arm's reach the planner can return a path whose end the
joint drives do not reach: the hand stops a centimetre or two short and tilts
10-20 deg (seen with the shoulder and elbow folded to their stops), which
releases the bottle off the pad. After each lowering the end
pose actually reached is compared with the command; when it is off by more than
``max_pos_err_m`` or ``max_rot_err_deg`` the hand rises back to the stand-off and
the next drop candidate (another yaw about the bottle's axis, or a drop a little
short of the centre) is tried. If none is reached cleanly, the hand goes back to
the candidate that came closest.
"""

import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)

ARM = {0: "left", 1: "right"}


class Output(TypedDict):
    yaw_deg: float
    pos_err_m: float
    rot_err_deg: float
    attempts: int


def _err(cmd: dict, got: dict) -> tuple[float, float]:
    p = np.array([cmd["position"][k] - got["position"][k] for k in "xyz"])
    qa = Rotation.from_quat([cmd["rotation"][k] for k in "xyzw"])
    qb = Rotation.from_quat([got["rotation"][k] for k in "xyzw"])
    return float(np.linalg.norm(p)), float(np.degrees((qa.inv() * qb).magnitude()))


def run(ctx: NodeContext, arm_id: int, candidates: list, max_pos_err_m: float = 0.008,
        max_rot_err_deg: float = 5.0) -> Output:
    best = None          # (index, pos err, rot err) of the closest drop reached so far
    at = None            # index of the candidate whose drop pose the hand is sitting at
    log = []
    for i, cand in enumerate(candidates):
        try:
            ctx.tool("robot.go_to_pose", arm_id=int(arm_id), pose=cand["preplace_pose"])
            at = None
            ctx.tool("robot.go_to_pose", arm_id=int(arm_id), pose=cand["place_pose"])
            at = i
        except Exception as exc:  # a refused plan raises and nothing moves
            log.append(f"yaw {cand['yaw_deg']} short {cand.get('short_m', 0.0)}: {exc}")
            continue
        got = ctx.tool("robot.get_ee_pose", arm_id=int(arm_id))["pose"]
        pe, re = _err(cand["place_pose"], got)
        log.append(f"yaw {cand['yaw_deg']} short {cand.get('short_m', 0.0)}: reached within {pe * 1000:.1f} mm / {re:.1f} deg")
        if best is None or pe + 0.002 * re < best[1] + 0.002 * best[2]:
            best = (i, pe, re)
        if pe <= max_pos_err_m and re <= max_rot_err_deg:
            logger.info("; ".join(log))
            return {"yaw_deg": cand["yaw_deg"], "pos_err_m": pe, "rot_err_deg": re, "attempts": i + 1}
        if i + 1 < len(candidates):
            try:
                ctx.tool("robot.go_to_pose", arm_id=int(arm_id), pose=cand["preplace_pose"])
                at = None
            except Exception as exc:
                log.append(f"back to stand-off refused: {exc}")
    if best is None:
        raise RuntimeError("no drop candidate could be executed: " + "; ".join(log))
    i, pe, re = best
    cand = candidates[i]
    if at != i:
        try:
            ctx.tool("robot.go_to_pose", arm_id=int(arm_id), pose=cand["preplace_pose"])
            ctx.tool("robot.go_to_pose", arm_id=int(arm_id), pose=cand["place_pose"])
        except Exception as exc:
            log.append(f"return to best refused: {exc}")
    logger.info("; ".join(log) + f"; settled for yaw {cand['yaw_deg']}")
    return {"yaw_deg": cand["yaw_deg"], "pos_err_m": pe, "rot_err_deg": re, "attempts": len(candidates)}
