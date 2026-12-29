"""robot.go_to_pose with the stall treated as a motion outcome, then checked.

The OSC servo raises when it stops improving for 25 ticks (e.g. a residual
wrist-rotation error, or the held bowl touching the plate). That is expected;
what matters is where the TCP ended up. This node reads the hand's own pose
after the move and only raises when the position is further than
``accept_m`` from the target (``accept_z_above_m`` lets a downward move stop
early on contact, as when lowering onto a support).
"""
import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    reached: bool
    pos_err_m: float
    stalled: bool
    achieved: dict


def run(ctx: NodeContext, pose: dict, tolerance: float = 0.01, accept_m: float = 0.015,
        accept_z_above_m: float = 0.0, max_steps: int = 0) -> Output:
    stalled = False
    try:
        kw = {"pose": pose, "tolerance": tolerance}
        if max_steps:
            kw["max_steps"] = int(max_steps)
        ctx.tool("robot.go_to_pose", **kw)
    except Exception as exc:  # stall / budget: judged below from the hand's own reading
        stalled = True
        msg = str(exc)
        if "stalled" not in msg and "budget" not in msg and "ticks" not in msg:
            raise
    ee = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    t = pose["position"]
    d = np.array([ee["x"] - t["x"], ee["y"] - t["y"], ee["z"] - t["z"]])
    err_xy = float(np.linalg.norm(d[:2]))
    dz = float(d[2])
    ok = err_xy <= accept_m and (abs(dz) <= accept_m or (0.0 < dz <= accept_z_above_m + accept_m))
    if stalled:
        log.info("stall", extra={"data": {"err_xy": err_xy, "dz": dz, "ok": ok}})
    if not ok:
        raise RuntimeError(f"move ended {err_xy * 1000:.1f} mm off in xy and {dz * 1000:+.1f} mm in z "
                           f"from target ({t['x']:.3f},{t['y']:.3f},{t['z']:.3f})")
    return {"reached": True, "pos_err_m": float(np.linalg.norm(d)), "stalled": stalled, "achieved": dict(ee)}
