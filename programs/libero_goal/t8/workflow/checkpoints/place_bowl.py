"""Diagnostic checkpoint sidecar (evaluator-only ground truth; never read by the policy)."""
from __future__ import annotations
import math
import numpy as np
from gap.builder import Subgraph, Ref, START, END
from gap.runtime.verify import Checkpoint as _Checkpoint

BOWL, PLATE = "akita_black_bowl_1", "plate_1"

def _xy(b):
    return [float(b.x), float(b.y)]

sg = Subgraph(name="place_bowl")
sg.add_checkpoint("bowl_on_plate", lambda w, o: bool(w.body(BOWL).is_on(w.body(PLATE))),
    diagnostics=lambda w, o: {"bowl": _xy(w.body(BOWL)) + [float(w.body(BOWL).bottom_z)], "plate": _xy(w.body(PLATE)) + [float(w.body(PLATE).top_z)]},
    rationale="bowl resting on the plate after release", validate=True)

CHECKPOINTS: list[_Checkpoint] = [
    _Checkpoint(name=_c.name, subgraph=sg.name, predicate=_c.predicate, diagnostics_fn=_c.diagnostics,
                rationale=_c.rationale, validate=_c.validate, weight=_c.weight)
    for _c in sg._checkpoints
]
