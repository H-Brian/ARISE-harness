"""Auto-generated checkpoint sidecar for subgraph `perceive_pad`.

Do not edit. The original builder block is preserved verbatim
below so the harness can re-exec it and capture predicate
lambdas with their original closure cells.
"""

from __future__ import annotations

import math

import numpy as np

from gap.builder import Subgraph, Ref, START, END
from gap.runtime.verify import Checkpoint as _Checkpoint

# --- original builder block ---
TABLE_Z = 0.74

sg = Subgraph(name="perceive_pad", skill="perceiving-objects-by-height")

def pad_seen(w, o):
    t = w.body("target")
    c = o["pad_center"]
    return abs(c["x"] - t.x) < 0.005 and abs(c["y"] - t.y) < 0.005


def pad_seen_diag(w, o):
    t = w.body("target")
    c = o["pad_center"]
    return {"dx_mm": 1000 * (c["x"] - t.x), "dy_mm": 1000 * (c["y"] - t.y)}


sg.add_checkpoint("pad_located", pad_seen, diagnostics=pad_seen_diag,
                  rationale="pad centre from the height band within 5 mm of the pad's pose", validate=True)
# --- end original builder block ---

CHECKPOINTS: list[_Checkpoint] = [
    _Checkpoint(
        name=_c.name,
        subgraph=sg.name,
        predicate=_c.predicate,
        diagnostics_fn=_c.diagnostics,
        rationale=_c.rationale,
        validate=_c.validate,
        weight=_c.weight,
    )
    for _c in sg._checkpoints
]
