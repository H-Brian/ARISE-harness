"""Move the TCP (fingertip centre) to a pose; the connector servos the hand frame, which sits
`tcp_to_hand_m` above the fingertips along the (top-down) approach. Move with the connector's IK move, bounded in control steps,
and report the residual from the hand's own pose reading."""
from typing import Any
import logging
import numpy as np
from gap import NodeContext
from typing import TypedDict as _TD


class Output(_TD, total=False):
    pass


log = logging.getLogger(__name__)


def run(ctx: NodeContext, pose: Any = None, max_steps: int = 60, tolerance: float = 0.02,
        dz: float = 0.0, max_err_m: float = 0.03,
        tcp_to_hand_m: float = 0.1) -> Output:
    target = {"position": dict(pose["position"]), "rotation": dict(pose["rotation"])}
    target["position"]["z"] = float(target["position"]["z"]) + float(dz) + float(tcp_to_hand_m)
    stalled = None
    try:
        ctx.tool("robot.go_to_pose", pose=target, max_steps=int(max_steps), tolerance=float(tolerance))
    except Exception as exc:  # servo stall / non-convergence: judged below by the hand's own reading
        stalled = str(exc)[:300]
    got = ctx.tool("robot.get_ee_pose")["pose"]
    e = np.array([got["position"][k] - target["position"][k] for k in "xyz"])
    err = float(np.linalg.norm(e))
    log.info("move_to", extra={"data": {"err_m": err, "target": target["position"], "got": got["position"], "stalled": stalled}})
    if err > max_err_m:
        raise RuntimeError(f"move_to missed target by {err*1000:.1f} mm (limit {max_err_m*1000:.0f} mm); {stalled}")
    return {"reached": got, "err_m": err, "stalled": stalled}
