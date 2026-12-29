"""Evaluator-side check for insert_sg: the native success predicate and the head's position in the hole frame."""
from gap.runtime.verify import Checkpoint
import numpy as np
from scipy.spatial.transform import Rotation


def _diag(world, outputs=None):
    head, hole, peg = world.body("peg_head"), world.body("box_hole"), world.body("peg")
    Rb = Rotation.from_quat(np.roll(np.asarray(hole.quaternion_wxyz, dtype=float), -1)).as_matrix()
    h = Rb.T @ (np.asarray(head.position) - np.asarray(hole.position))
    return {"head_in_hole_mm": [round(float(v) * 1000, 1) for v in h], "outputs": outputs}


def _inside(world, outputs=None):
    d = _diag(world)
    return d["head_in_hole_mm"][0] >= -15.0


CHECKPOINTS = [
    Checkpoint(name="head_in_hole", subgraph="insert_sg", predicate=_inside, diagnostics_fn=_diag, validate=True,
               rationale="the peg head is at least half-way into the hole (hole-frame x >= -15 mm)"),
]
