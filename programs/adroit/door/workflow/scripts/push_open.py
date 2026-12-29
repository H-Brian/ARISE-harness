"""Go round the door's free edge and push the leaf open from behind, until the camera sees it wide open."""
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


def run(ctx, hinge: Se3Pose, angle: float, open_at: float = 1.45, edge_r: float = 0.74, push_r: float = 0.45,
        push_lead: float = 0.4, max_steps: int = 120) -> Output:
    hinge, z = V.point(hinge), float(V.palm(ctx)[2, 3])
    behind = inside = False
    k = 0
    for k in range(int(max_steps)):
        angle = V.door_angle(ctx, hinge, angle)
        if angle > open_at:
            break
        out, n = V.leaf_dirs(angle)
        here = V.palm(ctx)[:3, 3] - hinge
        behind = here @ n > (0.0 if behind else 0.06)
        inside = behind and here @ out < push_r + (0.24 if inside else 0.20)
        if inside:            # behind the leaf: push it open
            a, r, off = angle + push_lead, push_r, 0.05
        elif behind:          # behind its plane, still outside the free edge: move in along its back
            a, r, off = angle, push_r, 0.10
        else:                 # in front: round the free edge
            a, r, off = angle, edge_r, 0.12
        out, n = V.leaf_dirs(a)
        p = hinge + r * out + off * n
        p[2] = z
        V.step_to(ctx, p, 0.05)
    return {"angle": float(angle), "steps": int(k)}
