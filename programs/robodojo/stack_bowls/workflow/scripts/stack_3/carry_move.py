"""Carry the held bowl to above the stack: a straight orientation-locked line at the carry height (no dip towards
the stack), then the arrival is checked with the arm's own ee reading (the line tool can stop short while reporting
ok). Short -> a cuRobo path to the same pose, then IK joints (each joint wrapped to the value nearest the current one)
along a joint-space path. Raises with the measured miss if the hand never arrives."""
import logging
import math
from typing import Any, TypedDict

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    method: str
    error_m: float


def _err(ctx, pose, arm_id):
    p = ctx.tool("robot.get_ee_pose", arm_id=int(arm_id))["pose"]["position"]
    q = pose["position"]
    return math.sqrt(sum((p[k] - q[k]) ** 2 for k in ("x", "y", "z")))


def run(ctx, pose: Any, arm_id: int = 0, max_joint_step: float = 0.04, speed_mps: float = 0.18,
        tol_m: float = 0.015, max_total_delta: float = 3.5) -> Output:
    errs = []
    try:
        ctx.tool("robot.move_linear", pose=pose, arm_id=int(arm_id), speed_mps=float(speed_mps))
    except Exception as e:  # noqa: BLE001
        errs.append("linear: " + str(e)[:200])
    err = _err(ctx, pose, arm_id)
    if err <= tol_m:
        return {"route": "carried", "method": "linear", "error_m": err}
    errs.append(f"linear stopped {err * 1000:.0f} mm short")
    try:
        ctx.tool("robot.go_to_pose", pose=pose, arm_id=int(arm_id), max_joint_step=float(max_joint_step))
    except Exception as e:  # noqa: BLE001
        errs.append("planned: " + str(e)[:200])
    err = _err(ctx, pose, arm_id)
    if err <= tol_m:
        log.info("carry", extra={"data": {"method": "planned", "errors": errs}})
        return {"route": "carried", "method": "planned", "error_m": err}
    js = ctx.tool("robot.get_joint_state", arm_id=int(arm_id))
    cur = [float(v) for v in js["positions"]]
    lims = js.get("limits") or [[-math.pi, math.pi]] * 6
    ik = ctx.tool("robot.solve_ik", pose=pose, arm_id=int(arm_id))
    if isinstance(ik, dict) and ik.get("reachable") and ik.get("joints") is not None:
        q = [float(v) for v in ik["joints"]]
        for i in range(len(q)):
            best = q[i]
            for k in (-2, -1, 1, 2):
                cand = q[i] + k * 2 * math.pi
                if lims[i][0] <= cand <= lims[i][1] and abs(cand - cur[i]) < abs(best - cur[i]):
                    best = cand
            q[i] = best
        total = sum(abs(a - b) for a, b in zip(q, cur))
        if total <= max_total_delta:
            ctx.tool("robot.move_to_joints", joint_config=q, arm_id=int(arm_id), max_joint_step=float(max_joint_step))
            err = _err(ctx, pose, arm_id)
            if err <= tol_m:
                log.info("carry", extra={"data": {"method": "joints", "errors": errs}})
                return {"route": "carried", "method": "joints", "error_m": err}
        errs.append(f"joints: total {total:.2f} rad, ended {err * 1000:.0f} mm off")
    else:
        errs.append(f"ik: {str(ik)[:150]}")
    raise RuntimeError("carry failed: " + " | ".join(errs))
