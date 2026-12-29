"""Lift and decide from the wrist camera whether the bowl came up with the hand.

The jaws pinch a thin wall, so the gripper opening cannot tell held from missed (it reads
~0 either way). Instead: a held bowl stays within a few cm of the wrist camera after the
lift, so many wrist-depth pixels above the finger band are close; a missed bowl stays on
the table, >= lift height farther away."""
import importlib.util
import logging
import os
import numpy as np
from gap import NodeContext
from gap_core.types import Quaternion, Vec3

_spec = importlib.util.spec_from_file_location("gap_bowl_servo", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib", "servo.py"))
servo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(servo)
log = logging.getLogger(__name__)


def run(ctx: NodeContext, rotation: Quaternion, lift: float = 0.07, tol: float = 0.015, max_steps: int = 12,
        near_m: float = 0.13, min_near_frac: float = 0.02):
    p, _ = servo.tcp(ctx)
    r = servo.move(ctx, [p[0], p[1], p[2] + lift], rotation, grip=1.0, max_steps=max_steps, tol=tol)
    obs = ctx.tool("robot.get_observation")
    cams = obs["cameras"]
    cams = list(cams.values()) if isinstance(cams, dict) else cams
    wd = np.asarray(next(c for c in cams if c["name"] == "robot0_eye_in_hand")["depth"], dtype=np.float64)
    roi = wd[:380]                       # above the finger band at the image bottom
    near_frac = float(np.mean(np.isfinite(roi) & (roi > 0) & (roi < near_m)))
    stats = {"near_frac": near_frac, "p10": float(np.percentile(roi, 10)), "p50": float(np.percentile(roi, 50)),
             "gripper_fraction": float(obs["arms"][0]["gripper_fraction"])}
    log.info("lift", extra={"data": {**stats, **r}})
    return {"exit": "held" if near_frac > min_near_frac else "missed", **stats, "steps": r["steps"]}
