"""Move one arm to an end pose and check the arrival against the hand's own reading.

RoboTwin's planner can return a plan whose execution ends off target; the
move is re-planned from where the hand stopped up to `retries` times. Returns
the joints at arrival (a later retreat retraces them in joint space).
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    joints: list
    error_m: float
    error_deg: float
    attempts: int


def run(ctx: NodeContext, pose: dict[str, Any], arm_id: int, tol_m: float = 0.003, tol_deg: float = 2.0,
        retries: int = 2) -> Output:
    want_p = np.array([pose["position"][k] for k in "xyz"])
    qb = pose["rotation"]
    rb = Rotation.from_quat([qb["x"], qb["y"], qb["z"], qb["w"]])
    last = ""
    for attempt in range(1, retries + 2):
        try:
            ctx.tool("robot.go_to_pose", pose=pose, arm_id=int(arm_id))
        except Exception as e:
            last = f"plan failed: {str(e)[:100]}"
            continue
        ee = ctx.tool("robot.get_ee_pose", arm_id=int(arm_id))["pose"]
        e_m = float(np.linalg.norm(np.array([ee["position"][k] for k in "xyz"]) - want_p))
        qa = ee["rotation"]
        ra = Rotation.from_quat([qa["x"], qa["y"], qa["z"], qa["w"]])
        e_deg = float(np.degrees((ra.inv() * rb).magnitude()))
        if e_m <= tol_m and e_deg <= tol_deg:
            joints = list(ctx.tool("robot.get_joint_state", arm_id=int(arm_id))["positions"])
            return {"joints": joints, "error_m": e_m, "error_deg": e_deg, "attempts": attempt}
        last = f"missed by {e_m * 1000:.1f} mm {e_deg:.1f} deg"
        log.info("miss", extra={"data": {"attempt": attempt, "mm": e_m * 1000, "deg": e_deg}})
    raise RuntimeError(f"move_checked: {last} after {retries + 1} attempts")
