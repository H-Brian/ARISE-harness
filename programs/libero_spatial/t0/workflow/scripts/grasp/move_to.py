"""Servo the TCP to a pose with a bounded tick budget; report the pose reached.

With `max_step_m` the move is streamed as intermediate targets at most that far
apart (one or two control ticks each), which caps the hand speed: a bowl held by
its rim swings about the jaw axis if it is carried at full speed.
A contact stall or a budget that runs out is an expected motion outcome: it is
read back from the arm's own pose and only raises when the TCP stopped further
than `tol_m` from the target.
"""
import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation, Slerp

log = logging.getLogger(__name__)


class Output(TypedDict):
    reached: dict
    error_m: float


def _cur(ctx):
    cur = ctx.tool("robot.get_ee_pose")
    return cur.get("pose", cur)


def run(ctx: NodeContext, pose: dict, max_steps: int = 40, tol_m: float = 0.02, max_step_m: float = 0.0) -> Output:
    note = ""
    b = np.array([pose["position"][k] for k in "xyz"])
    if max_step_m > 0:
        c = _cur(ctx)
        a = np.array([c["position"][k] for k in "xyz"])
        n = int(np.ceil(np.linalg.norm(b - a) / float(max_step_m)))
        if n > 1:
            rots = Rotation.from_quat([[c["rotation"][k] for k in "xyzw"], [pose["rotation"][k] for k in "xyzw"]])
            sl = Slerp([0.0, 1.0], rots)
            for i in range(1, n):
                t = i / n
                p = a + t * (b - a)
                x, y, z, w = sl([t]).as_quat()[0]
                wp = {"position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])},
                      "rotation": {"x": float(x), "y": float(y), "z": float(z), "w": float(w)}}
                try:
                    ctx.tool("robot.go_to_pose", pose=wp, max_steps=1)
                except Exception:
                    pass  # one tick toward each waypoint; convergence is judged at the end
    try:
        ctx.tool("robot.go_to_pose", pose=pose, max_steps=int(max_steps))
    except Exception as exc:  # stall / budget: judged from the reached pose below
        note = str(exc)[:300]
    cur = _cur(ctx)
    a = np.array([cur["position"][k] for k in "xyz"])
    err = float(np.linalg.norm(a - b))
    log.info("move", extra={"data": {"error_m": err, "note": note}})
    if err > tol_m:
        raise RuntimeError(f"move stopped {err:.3f} m from target (tol {tol_m}); {note}")
    return {"reached": cur, "error_m": err}
