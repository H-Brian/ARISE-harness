"""Move the hand to a pose and verify where it actually ended up.

``robot.go_to_pose`` / ``robot.go_to_pose_cartesian`` raise when the OSC servo
stalls; a stall a few millimetres short (a fingertip brushing the table, the
arm near the edge of its reach) is still a usable arrival. This node accepts an
arrival within ``accept_m`` of the target and raises (with the measured error)
otherwise, so the subgraph's error route only sees real misses.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    reached: dict[str, Any]
    error_m: float
    stalled: bool
    moved_m: float


def run(
    ctx: NodeContext,
    pose: dict[str, Any],
    cartesian: bool = False,
    accept_m: float = 0.012,
    tolerance: float = 0.0,
    rotation_only: bool = False,
    retries: int = 1,
    via_rise_m: float = 0.0,
) -> Output:
    """``rotation_only``: turn the wrist to ``pose``'s rotation where the hand is now
    (a large wrist turn blended with a long translation drives the OSC arm into
    its joint stops; turning first and translating second does not)."""
    before = ctx.tool("robot.get_ee_pose")["pose"]
    if rotation_only:
        pose = {"position": dict(before["position"]), "rotation": dict(pose["rotation"])}
    stalled = False
    p = lambda q: np.array([q["position"][k] for k in "xyz"])  # noqa: E731
    for attempt in range(1 + max(0, int(retries))):
        try:
            if cartesian:
                ctx.tool("robot.go_to_pose_cartesian", pose=pose)
            else:
                ctx.tool("robot.go_to_pose", pose=pose, tolerance=tolerance)
            break
        except Exception as exc:  # noqa: BLE001 - a stall is judged by the arrival below
            stalled = True
            log.info("stall", extra={"data": {"attempt": attempt, "msg": str(exc)[:300]}})
            now = ctx.tool("robot.get_ee_pose")["pose"]
            if float(np.linalg.norm(p(now) - p(pose))) <= accept_m:
                break
            if via_rise_m > 0.0 and attempt < retries:
                # stuck part-way: detour through a raised midpoint before retrying
                mid = (p(now) + p(pose)) / 2.0
                via = {"position": {"x": float(mid[0]), "y": float(mid[1]), "z": float(max(p(now)[2], p(pose)[2]) + via_rise_m)},
                       "rotation": dict(pose["rotation"])}
                try:
                    ctx.tool("robot.go_to_pose", pose=via)
                except Exception as exc2:  # noqa: BLE001
                    log.info("stall", extra={"data": {"attempt": attempt, "via": True, "msg": str(exc2)[:200]}})
    after = ctx.tool("robot.get_ee_pose")["pose"]
    err = float(np.linalg.norm(p(after) - p(pose)))
    moved = float(np.linalg.norm(p(after) - p(before)))
    log.info("move", extra={"data": {"err_mm": err * 1000, "moved_mm": moved * 1000, "stalled": stalled}})
    if err > accept_m:
        raise RuntimeError(f"move missed its target by {err * 1000:.1f} mm (stalled={stalled}, accept {accept_m * 1000:.0f} mm)")
    return {"reached": after, "error_m": err, "stalled": stalled, "moved_m": moved}
