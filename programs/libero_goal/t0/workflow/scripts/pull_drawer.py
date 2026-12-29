"""Pull the grasped drawer straight out along the face normal, holding the grasp orientation.

The pull is split into short straight legs so a stall (drawer at its stop, or the hand slipping) ends one leg
rather than the whole motion; the travel actually achieved is measured from the hand pose.
"""
from typing import Any, TypedDict
import logging
import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    travel_m: float
    evidence: str


def _vec(v: Any) -> np.ndarray:
    if isinstance(v, dict):
        return np.array([v["x"], v["y"], v["z"]], dtype=np.float64)
    return np.asarray(v, dtype=np.float64).reshape(3)


def _v3(a) -> dict[str, float]:
    return {"x": float(a[0]), "y": float(a[1]), "z": float(a[2])}


def run(ctx: NodeContext, face_normal: Any, rotation: dict, distance: float = 0.20, leg: float = 0.05) -> Output:
    n = _vec(face_normal)
    n[2] = 0.0
    n /= np.linalg.norm(n)
    start = _vec(ctx.tool("robot.get_ee_pose")["pose"]["position"])
    errs = []
    k = 0
    while True:
        k += 1
        d = min(distance, k * leg)
        tgt = start + d * n
        try:
            ctx.tool("robot.go_to_pose_cartesian", pose={"position": _v3(tgt), "rotation": rotation})
        except Exception as exc:
            errs.append(str(exc)[:160])
            break
        if d >= distance:
            break
    end = _vec(ctx.tool("robot.get_ee_pose")["pose"]["position"])
    travel = float((end - start) @ n)
    ev = f"pulled {1000 * travel:.0f} mm along the normal; errors: {errs}"
    log.info("pull", extra={"data": {"travel": travel, "errors": errs}})
    return {"route": "pulled", "travel_m": travel, "evidence": ev}
