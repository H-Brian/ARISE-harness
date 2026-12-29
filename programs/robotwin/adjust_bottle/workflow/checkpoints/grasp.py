"""Postconditions of the grasp subgraph (diagnostic, privileged ground truth)."""
from gap.runtime.verify import Checkpoint


def _z(w):
    return float(w.body("bottle").z)


CHECKPOINTS = [
    Checkpoint(
        name="bottle_lifted",
        subgraph="grasp",
        predicate=lambda w, o=None: _z(w) > 0.80,
        rationale="after the lift the bottle must be off the table (held in the jaws)",
        validate=True,
        diagnostics_fn=lambda w, o=None: {"bottle_z": _z(w)},
    ),
]
