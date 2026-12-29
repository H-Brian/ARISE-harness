"""Pull the door open by its handle. Every control step the camera measures the door's angle, and the palm's goal is the
grasp carried along the door's arc a little ahead of it. Stops when the door swings by itself."""
import importlib.util
import pathlib
from typing import Any, TypedDict

import numpy as np
from gap_core.types import Se3Pose

spec = importlib.util.spec_from_file_location("door_vision", pathlib.Path(__file__).with_name("door_vision.py"))
V = importlib.util.module_from_spec(spec); spec.loader.exec_module(V)


class Output(TypedDict):
    angle: float
    steps: int


def run(ctx, hinge: Se3Pose, stop_at: float = 0.82, lead: float = 0.12, speed: float = 0.012, moving_at: float = 0.25,
        moving_lead: float = 0.15, moving_speed: float = 0.015, free_after: float = 0.7, max_steps: int = 100) -> Output:
    hinge = V.point(hinge)
    start, angle, first, k = V.palm(ctx), 0.0, None, 0
    for k in range(int(max_steps)):
        angle = V.door_angle(ctx, hinge, angle)
        first = angle if first is None else first
        if angle > stop_at:
            break
        moving = angle > moving_at
        goal = V.turn_about(start, [0, 0, 1], angle - first + (moving_lead if moving else lead), hinge)
        V.step_to(ctx, goal, moving_speed if moving else speed, position_only=angle > free_after)
    return {"angle": float(angle), "steps": int(k)}
