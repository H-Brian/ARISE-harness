"""Open the hand while the door swings and take it out of the lever's way: first ahead of the leaf, then toward the
robot. The door keeps swinging."""
import importlib.util
import pathlib
from typing import Any, TypedDict

import numpy as np
from gap_core.types import Se3Pose

spec = importlib.util.spec_from_file_location("door_vision", pathlib.Path(__file__).with_name("door_vision.py"))
V = importlib.util.module_from_spec(spec); spec.loader.exec_module(V)


class Output(TypedDict):
    angle: float


def run(ctx, hinge: Se3Pose, angle: float, ahead_steps: int = 9, ahead: float = 0.03, back_steps: int = 9,
        back: float = 0.04) -> Output:
    hinge = V.point(hinge)
    p = V.palm(ctx)[:3, 3]
    ctx.tool("robot.set_hand", joints=[0.0] * 22, settle_steps=1)
    for i in range(int(ahead_steps) + int(back_steps)):
        angle = V.door_angle(ctx, hinge, angle)
        if i < int(ahead_steps):
            p = p - ahead * V.leaf_dirs(angle)[1]
        else:
            p = (V.palm(ctx)[:3, 3] if i == int(ahead_steps) else p) + [0.0, -back, 0.0]
        V.step_to(ctx, p, 0.045)
    return {"angle": float(angle)}
