"""Postconditions of the carry subgraph (diagnostic, privileged ground truth)."""
from gap.runtime.verify import Checkpoint


def _xyz(w):
    b = w.body("bottle")
    return [float(b.x), float(b.y), float(b.z)]


CHECKPOINTS = [
    Checkpoint(
        name="held_out_to_side",
        subgraph="carry",
        predicate=lambda w, o=None: _xyz(w)[2] > 0.9 and abs(_xyz(w)[0]) > 0.15,
        rationale="bottle above 0.9 m and outside |x| = 0.15 on its side",
        validate=True,
        diagnostics_fn=lambda w, o=None: {"bottle_xyz": _xyz(w)},
    ),
]
