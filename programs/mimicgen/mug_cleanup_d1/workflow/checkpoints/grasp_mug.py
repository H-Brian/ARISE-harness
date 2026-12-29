"""Diagnostic postcondition for subgraph 'grasp_mug' (evaluator-side, privileged; never graph dataflow)."""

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
    return float(_mug(world).position[2]) > -0.02 and _upright(world) > 0.99


CHECKPOINTS = [Checkpoint(name="mug_lifted", subgraph="grasp_mug", predicate=_pred, validate=True,
                          rationale="mug carried clear of the table, still roughly upright",
                          diagnostics_fn=lambda world: {"mug_z": float(_mug(world).position[2]), "upright": _upright(world)})]
