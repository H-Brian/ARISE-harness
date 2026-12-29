"""Auto-generated checkpoint sidecar for subgraph `grasp_mouse`.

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

sg = Subgraph(name="grasp_mouse", skill="generic")

def mouse_lifted(w, o):
    return w.body("mouse").z > TABLE_Z + 0.05


def mouse_lifted_diag(w, o):
    m = w.body("mouse")
    return {"mouse_z": float(m.z), "mouse_xy": [float(m.x), float(m.y)],
            "quat_wxyz": [float(v) for v in m.quaternion_wxyz]}


sg.add_checkpoint("mouse_held", mouse_lifted, diagnostics=mouse_lifted_diag,
                  rationale="after the lift the mouse hangs in the jaws, > 5 cm above the table", validate=True)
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
