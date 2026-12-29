"""Diagnostic postcondition for subgraph 'open_drawer' (evaluator-side, privileged; never graph dataflow)."""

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


def _pred(world):
    return _slide(world) < -0.10


CHECKPOINTS = [Checkpoint(name="drawer_open", subgraph="open_drawer", predicate=_pred, validate=True,
                          rationale="drawer slide pulled past -0.10 m so the mug fits the exposed floor",
                          diagnostics_fn=lambda world: {"slide": _slide(world)})]
