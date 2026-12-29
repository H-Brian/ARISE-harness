"""Move one arm to a pose along a straight line and check the arrival with the arm's own ee reading. The line
tool can stop short (IK per frame) while reporting ok, so a hand more than tol_m off gets one cuRobo path to the
same pose; still off -> raise with the measured miss (the caller's next attempt then picks another option)."""
import logging
import math
from typing import Any, TypedDict

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    error_m: float
    method: str


def _err(ctx, pose, arm_id):
    p = ctx.tool("robot.get_ee_pose", arm_id=int(arm_id))["pose"]["position"]
    q = pose["position"]
    return math.sqrt(sum((p[k] - q[k]) ** 2 for k in ("x", "y", "z")))


def run(ctx, pose: Any, arm_id: int = 0, speed_mps: float = 0.08, tol_m: float = 0.012) -> Output:
    method = "linear"
    try:
        ctx.tool("robot.move_linear", pose=pose, arm_id=int(arm_id), speed_mps=float(speed_mps))
    except Exception as e:  # noqa: BLE001
        log.info("reach_linear_error", extra={"data": {"error": str(e)[:200]}})
    err = _err(ctx, pose, arm_id)
    if err > tol_m:
        method = "planned"
        log.info("reach_retry", extra={"data": {"linear_error_m": err}})
        try:
            ctx.tool("robot.go_to_pose", pose=pose, arm_id=int(arm_id), max_joint_step=0.04)
        except Exception as e:  # noqa: BLE001
            log.info("reach_planned_error", extra={"data": {"error": str(e)[:200]}})
        err = _err(ctx, pose, arm_id)
    if err > tol_m:
        raise RuntimeError(f"hand stopped {err * 1000:.0f} mm from the commanded pose (tol {tol_m * 1000:.0f} mm)")
    return {"route": "reached", "error_m": float(err), "method": method}
