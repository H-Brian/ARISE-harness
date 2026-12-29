"""Lower until the bowl bottom is just above the plate, open the jaws, lift clear."""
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


BOWL_HEIGHT = 0.05  # rim above the bowl bottom (top of the rim band seen in depth)


def run(ctx: NodeContext, bowl: Vec3, plate: Vec3, target_xy: Vec3, grasp_z: float, rotation: Quaternion, finger_drop: float,
        release_above: float = 0.008, tol: float = 0.006, max_steps: int = 20, open_steps: int = 6,
        retreat: float = 0.05):
    # grasp_z is the fingertip height at the grasp; keep the fingertip-to-bowl-bottom relation
    tip_above_bottom = grasp_z - (bowl["z"] - BOWL_HEIGHT)
    z = plate["z"] + tip_above_bottom + release_above + finger_drop
    r = servo.move(ctx, [target_xy["x"], target_xy["y"], z], rotation, grip=1.0, max_steps=max_steps, tol=tol)
    servo.hold(ctx, rotation, -1.0, open_steps)
    r2 = servo.move(ctx, [target_xy["x"], target_xy["y"], z + retreat], rotation, grip=-1.0, max_steps=8, tol=0.02)
    log.info("release", extra={"data": {"z": z, "lower": r, "retreat": r2}})
    return {"exit": "placed", "steps": r["steps"] + open_steps + r2["steps"]}
