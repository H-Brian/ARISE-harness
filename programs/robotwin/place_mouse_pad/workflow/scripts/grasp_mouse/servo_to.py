"""Drive one arm to an end pose and make sure it got there.

RoboTwin's planner reaches almost every pose to ~2 mm, but now and then a
plan ends with the hand ~3-4 cm and ~15 deg away from the target (seen while
carrying the mouse over the pad), and a release from there misses the pad.
After each motion the hand's own end-pose reading is compared with the
command; if it is further than tol_m (or tol_deg) the hand first goes back
to recover_pose (a pose it reached well just before, when given; otherwise
up_m straight up) and the motion is planned again from there - the planner
is not deterministic and the next plan normally ends where it should.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)


class Output(TypedDict):
    error_mm: float
    error_deg: float
    attempts: int
    reached: bool


def _err(ctx: NodeContext, arm_id: int, pose: dict) -> tuple[float, float]:
    ee = ctx.tool("robot.get_ee_pose", arm_id=arm_id)["pose"]
    a, c = ee["position"], pose["position"]
    d = float(np.linalg.norm([a["x"] - c["x"], a["y"] - c["y"], a["z"] - c["z"]]))
    qa, qc = ee["rotation"], pose["rotation"]
    ra = Rotation.from_quat([qa["x"], qa["y"], qa["z"], qa["w"]])
    rc = Rotation.from_quat([qc["x"], qc["y"], qc["z"], qc["w"]])
    return d, float(np.degrees((ra.inv() * rc).magnitude()))


def run(
    ctx: NodeContext,
    arm_id: int = 1,
    pose: Any = None,
    recover_pose: Any = None,
    max_attempts: int = 3,
    tol_m: float = 0.006,
    tol_deg: float = 4.0,
    up_m: float = 0.05,
) -> Output:
    history = []
    d, a = float("inf"), float("inf")
    for i in range(max(1, int(max_attempts))):
        try:
            if i > 0:
                back = recover_pose
                if back is None:
                    back = {"position": dict(pose["position"]), "rotation": pose["rotation"]}
                    back["position"]["z"] = float(back["position"]["z"]) + up_m
                ctx.tool("robot.go_to_pose", arm_id=arm_id, pose=back)
            ctx.tool("robot.go_to_pose", arm_id=arm_id, pose=pose)
        except Exception as e:  # noqa: BLE001
            history.append({"attempt": i, "error": str(e)[:200]})
            continue
        d, a = _err(ctx, arm_id, pose)
        history.append({"attempt": i, "err_mm": round(1000 * d, 1), "err_deg": round(a, 1)})
        if d <= tol_m and a <= tol_deg:
            break
    reached = d <= tol_m and a <= tol_deg
    (logger.info if reached else logger.warning)("servo_to", extra={"data": {"history": history}})
    if not np.isfinite(d):
        raise RuntimeError(f"planner found no path to the pose: {history}")
    return {"error_mm": 1000 * d, "error_deg": a, "attempts": len(history), "reached": bool(reached)}
