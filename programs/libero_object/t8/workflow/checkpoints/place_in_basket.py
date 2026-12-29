"""Auto-generated checkpoint sidecar for subgraph `place_in_basket`.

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
SCRIPTS = {'perceive_by_height': 'scripts/perceive_scene/perceive_by_height.py', 'perceive_scene': 'scripts/perceive_scene/perceive_scene.py', 'hover_over_target': 'scripts/approach_pudding/hover_over_target.py', 'refine_target': 'scripts/approach_pudding/refine_target.py', 'descend_to_grasp': 'scripts/approach_pudding/descend_to_grasp.py', 'lift_held': 'scripts/grasp_pudding/lift_held.py', 'carry_into_basket': 'scripts/place_in_basket/carry_into_basket.py'}
GRIP_BELOW_TOP = 0.011


def _region(w):
    b = w.body("basket_1_main").position
    c = np.array([b[0], b[1], b[2] + 0.072])
    return c, c - np.array([0.061, 0.061, 0.080]), c + np.array([0.061, 0.061, 0.070])

sg = Subgraph(name="place_in_basket", skill="generic")
sg.add_input("basket_center", type_name="Vec3")
sg.add_input("basket_top_z", type_name="float")
sg.add_node("carry", type="script", script=SCRIPTS["carry_into_basket"],
            inputs={"basket_center": Ref("in.basket_center"), "basket_top_z": Ref("in.basket_top_z")})
sg.add_node("release", type="tool", tool="robot.open_gripper", inputs={"settle_steps": 15})
sg.add_exit("placed")
for a, b in [(START, "carry"), ("carry", "release"), ("release", "placed"), ("placed", END)]:
    sg.add_edge(a, b)
sg.set_on_error("blocked")

def _in_basket(w, o):
    p = w.body("chocolate_pudding_1_main").position
    _, lo, hi = _region(w)
    return bool(all(lo[i] < p[i] < hi[i] for i in range(3)))

def _place_diag(w, o):
    p = w.body("chocolate_pudding_1_main")
    c, _, _ = _region(w)
    return {"pudding": [float(v) for v in p.position], "region": [float(v) for v in c],
            "ee": [float(v) for v in w.robot().ee_position]}

sg.add_checkpoint("pudding_in_basket", _in_basket, diagnostics=_place_diag, validate=True,
                  rationale="pudding origin inside the basket contain region")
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
