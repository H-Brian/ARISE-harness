"""Auto-generated checkpoint sidecar for subgraph `perceive_mouse`.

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

sg = Subgraph(name="perceive_mouse", skill="perceiving-objects-by-height")

def mouse_seen(w, o):
    m = w.body("mouse")
    c = o["mouse_obb"]["center"]
    return abs(c["x"] - m.x) < 0.01 and abs(c["y"] - m.y) < 0.01


def mouse_seen_diag(w, o):
    m = w.body("mouse")
    c = o["mouse_obb"]["center"]
    return {"dx_mm": 1000 * (c["x"] - m.x), "dy_mm": 1000 * (c["y"] - m.y), "yaw_deg": o.get("mouse_yaw_deg"),
            "quat_wxyz": [float(v) for v in m.quaternion_wxyz], "height_mm": 1000 * o.get("mouse_height_m", 0)}


sg.add_checkpoint("mouse_located", mouse_seen, diagnostics=mouse_seen_diag,
                  rationale="head-camera footprint centre within 1 cm of the mouse origin", validate=True)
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
