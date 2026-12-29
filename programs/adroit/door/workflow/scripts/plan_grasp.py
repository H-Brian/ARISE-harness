"""Where the palm goes to grasp the lever, from the measured handle, and how the fingers close.

The palm keeps its starting orientation turned by a yaw, a pitch and a roll (about the world z, x and y axes), and sits
at an offset from the middle of the lever. The four fingers curl alike and the thumb folds across. The numbers come
from a random search in simulation on development scenes, started from uniform ranges."""
import importlib.util
import pathlib
from typing import Any, TypedDict

import numpy as np
from gap_core.types import Se3Pose

spec = importlib.util.spec_from_file_location("door_vision", pathlib.Path(__file__).with_name("door_vision.py"))
V = importlib.util.module_from_spec(spec); spec.loader.exec_module(V)


class Output(TypedDict):
    grasp: Any
    pre: Any
    turn_axis: Any
    turn_center: Any
    closed: list


def run(ctx, lever: Se3Pose, hub: Se3Pose, along: float, front: float, up: float, yaw: float, pitch: float, roll: float,
        knuckle: float, middle: float, tip: float, thumb_turn: float, thumb_fold: float, thumb_tip: float,
        pre_front: float = 0.06) -> Output:
    centre = V.point(lever)
    M = V.palm(ctx)
    M[:3, :3] = V.rot([0, 0, 1], yaw) @ V.rot([1, 0, 0], pitch) @ V.rot([0, 1, 0], roll) @ M[:3, :3]
    M[:3, 3] = centre + [along, -front, up]
    pre = M.copy(); pre[1, 3] -= pre_front
    curl = [knuckle, middle, tip]                      # joints J2, J1, J0 of each finger; J3 and J4 spread them (0)
    closed = [0.0, *curl] * 3 + [0.0, 0.0, *curl] + [thumb_turn, thumb_fold, 0.0, 0.0, -thumb_tip]
    return {"closed": [float(v) for v in closed], "grasp": V.to_pose(M), "pre": V.to_pose(pre),
            "turn_axis": [0.0, 1.0, 0.0], "turn_center": V.point(hub).tolist()}
