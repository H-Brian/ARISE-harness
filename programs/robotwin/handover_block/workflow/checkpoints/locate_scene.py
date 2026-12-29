"""Auto-generated checkpoint sidecar for subgraph `locate_scene`.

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
sg = Subgraph(name='locate_scene', skill='generic')

def box_state(w):
    return {"box": np.round(np.asarray(w.body("box").position, float), 4).tolist(),
            "pad": np.round(np.asarray(w.body("target_box").position, float), 4).tolist()}

def located_block(w, o):
    b = np.asarray(w.body("box").position, float)
    p = np.asarray(w.body("target_box").position, float)
    bc, pc = o["block_obb"]["center"], o["pad_obb"]["center"]
    return (abs(bc["x"] - b[0]) < 0.015 and abs(bc["y"] - b[1]) < 0.015
            and abs(pc["x"] - p[0]) < 0.015 and abs(pc["y"] - p[1]) < 0.015)

sg.add_checkpoint("located_within_15mm", located_block, diagnostics=box_state, validate=True,
                  rationale="camera-located block and pad centres within 1.5 cm of the simulator's")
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
