"""Auto-generated checkpoint sidecar for subgraph `place_on_pad`.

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

sg = Subgraph(name="place_on_pad", skill="generic")

def on_pad(w, o):
    m, t = w.body("mouse"), w.body("target")
    return abs(m.x - t.x) < 0.015 and abs(m.y - t.y) < 0.012


def on_pad_diag(w, o):
    m, t = w.body("mouse"), w.body("target")
    q = [abs(float(v)) for v in m.quaternion_wxyz]
    return {"dx_mm": 1000 * (m.x - t.x), "dy_mm": 1000 * (m.y - t.y), "mouse_z": float(m.z),
            "qyqz": q[2] * q[3], "qwqx": q[0] * q[1]}


sg.add_checkpoint("mouse_on_pad", on_pad, diagnostics=on_pad_diag,
                  rationale="mouse origin within 1.5 cm (x) / 1.2 cm (y) of the pad centre", validate=True)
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
