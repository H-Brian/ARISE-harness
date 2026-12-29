"""Descend straight onto the rim and close the jaws on the bowl wall."""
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



def run(ctx: NodeContext, bowl: Vec3, rotation: Quaternion, grasp_xy: Vec3, finger_drop: float, depth_below_rim: float = 0.025,
        tol: float = 0.005, max_steps: int = 20, close_steps: int = 10):
    target = [grasp_xy["x"], grasp_xy["y"], bowl["z"] - depth_below_rim + finger_drop]
    r = servo.move(ctx, target, rotation, grip=-1.0, max_steps=max_steps, tol=tol)
    servo.hold(ctx, rotation, 1.0, close_steps)
    log.info("descend", extra={"data": r})
    return {"grasp_z": float(target[2] - finger_drop), "steps": r["steps"] + close_steps}
