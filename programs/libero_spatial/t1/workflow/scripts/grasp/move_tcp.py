"""Servo the TCP to (anchor + offset) with a fixed top-down wrist (jaws close along base y, as seen in the wrist camera).

A motion leg that stalls or runs out of ticks is not fatal by itself: the achieved pose is
re-read and the leg only raises when it ended farther than ``accept_err`` from the target.
"""
from __future__ import annotations

import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)

TOPDOWN_X_CLOSE = {"w": 0.0, "x": 0.7071067811865476, "y": -0.7071067811865476, "z": 0.0}


def _qmul(a, b):
    return {"w": a["w"]*b["w"] - a["x"]*b["x"] - a["y"]*b["y"] - a["z"]*b["z"],
            "x": a["w"]*b["x"] + a["x"]*b["w"] + a["y"]*b["z"] - a["z"]*b["y"],
            "y": a["w"]*b["y"] - a["x"]*b["z"] + a["y"]*b["w"] + a["z"]*b["x"],
            "z": a["w"]*b["z"] + a["x"]*b["y"] - a["y"]*b["x"] + a["z"]*b["w"]}


def wrist(yaw_deg: float) -> dict:
    """Top-down wrist turned by yaw_deg about base z (0 = jaws close along base y)."""
    h = np.radians(float(yaw_deg)) / 2.0
    return _qmul({"w": float(np.cos(h)), "x": 0.0, "y": 0.0, "z": float(np.sin(h))}, TOPDOWN_X_CLOSE)


class Output(TypedDict):
    target: dict
    achieved: dict
    error_m: float


def run(ctx: NodeContext, anchor: dict, dx: float = 0.0, dy: float = 0.0, z: float = 0.2,
        z_is_absolute: bool = False, max_steps: int = 60, accept_err: float = 0.02,
        yaw_deg: float = 0.0, settle_rounds: int = 0, settle_tol: float = 0.004, settle_wait: int = 2) -> Output:
    tz = float(z) if z_is_absolute else float(anchor.get("z", 0.0)) + float(z)
    tgt = {"x": float(anchor["x"]) + float(dx), "y": float(anchor["y"]) + float(dy), "z": tz}
    status = "reached"
    try:
        ctx.tool("robot.go_to_pose", pose={"position": tgt, "rotation": wrist(yaw_deg)},
                 max_steps=int(max_steps))
    except Exception as e:  # stall / not converged: judge by where the hand actually is
        status = "partial: " + str(e)[:200]
    pose = {"position": tgt, "rotation": wrist(yaw_deg)}
    rounds = 0
    for _ in range(int(settle_rounds)):
        # the servo stops inside 5 mm while the arm still carries momentum: let it show,
        # then actively pull back (a zero-delta hold re-anchors to the drifting pose)
        ctx.tool("robot.wait_steps", steps=int(settle_wait))
        ee = ctx.tool("robot.get_ee_pose")["pose"]["position"]
        e = float(np.linalg.norm([ee["x"] - tgt["x"], ee["y"] - tgt["y"], ee["z"] - tgt["z"]]))
        if e <= settle_tol:
            break
        rounds += 1
        try:
            ctx.tool("robot.go_to_pose", pose=pose, max_steps=30)
        except Exception as ex:
            status = "partial(settle): " + str(ex)[:200]
    ee = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    err = float(np.linalg.norm([ee["x"] - tgt["x"], ee["y"] - tgt["y"], ee["z"] - tgt["z"]]))
    log.info("move", extra={"data": {"target": tgt, "achieved": ee, "err": err, "status": status, "settle_rounds": rounds}})
    if err > accept_err:
        raise RuntimeError(f"move_tcp: ended {err:.4f} m from target {tgt} ({status})")
    return {"target": tgt, "achieved": dict(ee), "error_m": err}
