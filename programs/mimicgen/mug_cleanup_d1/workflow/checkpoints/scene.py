"""Diagnostic postcondition for subgraph 'scene' (evaluator-side, privileged; never graph dataflow)."""

import numpy as np
from gap.runtime.verify.checkpoints import Checkpoint

MUG = "cleanup_object_main"
SLIDE = "DrawerObject_goal_slidey"


def _slide(world):
    return float(world.articulation(SLIDE).position)


def _mug(world):
    return world.body(MUG)


def _upright(world):
    q = np.asarray(_mug(world).quaternion_wxyz, dtype=float)
    w, x, y, z = q / np.linalg.norm(q)
    return float(1.0 - 2.0 * (x * x + y * y))      # z-axis . world z


def _pred(world, outputs):
    c = np.asarray((outputs or {})["mug"]["center"][:2], dtype=float)
    return float(np.linalg.norm(np.asarray(_mug(world).position[:2]) - c)) < 0.035


def _diag(world, outputs):
    c = (outputs or {}).get("mug", {}).get("center")
    return {"mug_body_xy": [float(v) for v in _mug(world).position[:2]], "perceived_center": c}


CHECKPOINTS = [Checkpoint(name="mug_localized", subgraph="scene", predicate=_pred, validate=True,
                          rationale="perceived mug axis lies within 35 mm of the mug body origin (handle offset ~18 mm)",
                          diagnostics_fn=_diag)]
