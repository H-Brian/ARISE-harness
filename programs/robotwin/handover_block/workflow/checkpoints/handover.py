"""Auto-generated checkpoint sidecar for subgraph `handover`.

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
sg = Subgraph(name='handover', skill='generic')

def box_state(w):
    return {"box": np.round(np.asarray(w.body("box").position, float), 4).tolist(),
            "pad": np.round(np.asarray(w.body("target_box").position, float), 4).tolist()}

def right_holds_block(w):
    return float(w.body("box").position[2]) > 0.80

sg.add_checkpoint("block_held_by_right", right_holds_block, diagnostics=box_state, validate=True,
                  rationale="after the left released and went home the block is still off the table")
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
