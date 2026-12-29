"""Carry the held bowl at a safe height until the bowl centre is over the plate centre."""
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



def run(ctx: NodeContext, bowl: Vec3, plate: Vec3, grasp_xy: Vec3, rotation: Quaternion, carry_z: float = 0.2,
        tol: float = 0.012, max_steps: int = 30):
    tx = plate["x"] + (grasp_xy["x"] - bowl["x"])
    ty = plate["y"] + (grasp_xy["y"] - bowl["y"])
    r = servo.move(ctx, [tx, ty, carry_z], rotation, grip=1.0, max_steps=max_steps, tol=tol)
    log.info("carry", extra={"data": r})
    return {"target_xy": {"x": float(tx), "y": float(ty), "z": float(carry_z)}, "steps": r["steps"]}
