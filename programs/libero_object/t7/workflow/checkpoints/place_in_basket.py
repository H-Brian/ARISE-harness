"""Diagnostic checkpoint for place_in_basket."""
from __future__ import annotations
from gap.runtime.verify import Checkpoint


def _diag(w, o):
    m, b = w.body("milk_1"), w.body("basket_1")
    return {"milk_pos": [float(v) for v in m.position], "basket_pos": [float(v) for v in b.position]}


CHECKPOINTS = [
    Checkpoint(name="milk_over_basket", subgraph="place_in_basket",
               predicate=lambda w: abs(w.body("milk_1").x - w.body("basket_1").x) < 0.06 and abs(w.body("milk_1").y - w.body("basket_1").y) < 0.06,
               diagnostics_fn=_diag, rationale="milk released over the basket", validate=True),
]
