"""Diagnostic checkpoint sidecar (evaluator-only ground truth; never read by the policy)."""
from __future__ import annotations
import math
import numpy as np
from gap.builder import Subgraph, Ref, START, END
from gap.runtime.verify import Checkpoint as _Checkpoint

BOWL, PLATE = "akita_black_bowl_1", "plate_1"

def _xy(b):
    return [float(b.x), float(b.y)]

sg = Subgraph(name="grasp_bowl")
sg.add_checkpoint("bowl_lifted", lambda w, o: float(w.body(BOWL).bottom_z) > float(w.body(PLATE).top_z) + 0.01,
    diagnostics=lambda w, o: {"bowl": _xy(w.body(BOWL)) + [float(w.body(BOWL).bottom_z)], "grasped": bool(w.body(BOWL).is_grasped())},
    rationale="bowl off the table after the lift", validate=True)

CHECKPOINTS: list[_Checkpoint] = [
    _Checkpoint(name=_c.name, subgraph=sg.name, predicate=_c.predicate, diagnostics_fn=_c.diagnostics,
                rationale=_c.rationale, validate=_c.validate, weight=_c.weight)
    for _c in sg._checkpoints
]
