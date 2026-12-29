"""After a missed grasp: open the jaws and move the hand back out of the agentview
camera's line of sight to the bowl, so the bowl can be re-perceived."""
import importlib.util
import logging
import os
from gap import NodeContext
from gap_core.types import Quaternion

_spec = importlib.util.spec_from_file_location("gap_bowl_servo", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib", "servo.py"))
servo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(servo)
log = logging.getLogger(__name__)


def run(ctx: NodeContext, rotation: Quaternion, view_x: float = 0.5, view_y: float = 0.0, view_z: float = 0.33,
        max_steps: int = 16):
    servo.hold(ctx, rotation, -1.0, 2)
    r = servo.move(ctx, [view_x, view_y, view_z], rotation, grip=-1.0, max_steps=max_steps, tol=0.04)
    log.info("clear_view", extra={"data": r})
    return {"exit": "clear", "steps": r["steps"]}
