"""Diagnostic checkpoint sidecar (evaluator-only ground truth; never read by the policy)."""
from __future__ import annotations
import math
import numpy as np
from gap.builder import Subgraph, Ref, START, END
from gap.runtime.verify import Checkpoint as _Checkpoint

BOWL, PLATE = "akita_black_bowl_1", "plate_1"

def _xy(b):
    return [float(b.x), float(b.y)]

def _err(b, c):
    return math.hypot(float(b.x) - c["x"], float(b.y) - c["y"])

sg = Subgraph(name="perceive_scene")
sg.add_checkpoint("bowl_located", lambda w, o: _err(w.body(BOWL), o["bowl_center"]) < 0.012,
    diagnostics=lambda w, o: {"bowl_err_m": _err(w.body(BOWL), o["bowl_center"]), "plate_err_m": _err(w.body(PLATE), o["plate_center"]),
                              "bowl_true": _xy(w.body(BOWL)) + [float(w.body(BOWL).bottom_z), float(w.body(BOWL).top_z)],
                              "plate_true": _xy(w.body(PLATE)) + [float(w.body(PLATE).bottom_z), float(w.body(PLATE).top_z)],
                              "bowl_est": o["bowl_center"], "plate_est": o["plate_center"]},
    rationale="perceived bowl centre within 12 mm of the true bowl", validate=True)
sg.add_checkpoint("plate_located", lambda w, o: _err(w.body(PLATE), o["plate_center"]) < 0.012,
    rationale="perceived plate centre within 12 mm of the true plate", validate=True)

CHECKPOINTS: list[_Checkpoint] = [
    _Checkpoint(name=_c.name, subgraph=sg.name, predicate=_c.predicate, diagnostics_fn=_c.diagnostics,
                rationale=_c.rationale, validate=_c.validate, weight=_c.weight)
    for _c in sg._checkpoints
]
