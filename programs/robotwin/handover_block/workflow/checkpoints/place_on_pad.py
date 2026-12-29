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
sg = Subgraph(name='place_on_pad', skill='generic')

def box_state(w):
    return {"box": np.round(np.asarray(w.body("box").position, float), 4).tolist(),
            "pad": np.round(np.asarray(w.body("target_box").position, float), 4).tolist()}

def block_on_pad(w):
    b = np.asarray(w.body("box").position, float)
    p = np.asarray(w.body("target_box").position, float)
    return abs(b[0] - p[0]) < 0.03 and abs(b[1] - p[1]) < 0.03 and b[2] < 0.86

sg.add_checkpoint("block_on_pad", block_on_pad, diagnostics=box_state, validate=True,
                  rationale="block centre within 3 cm of the pad centre in x and y and resting low")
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
