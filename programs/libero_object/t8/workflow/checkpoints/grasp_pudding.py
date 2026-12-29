"""Auto-generated checkpoint sidecar for subgraph `grasp_pudding`.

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

sg = Subgraph(name="grasp_pudding", skill="generic")
sg.add_node("observe_at_grasp", type="tool", tool="robot.get_observation")
sg.add_node("close", type="tool", tool="robot.close_gripper", inputs={"settle_steps": 20})
sg.add_node("lift", type="script", script=SCRIPTS["lift_held"], inputs={"carry_z": 0.30})
sg.add_exit("grasped")
for a, b in [(START, "observe_at_grasp"), ("observe_at_grasp", "close"), ("close", "lift"),
             ("lift", "grasped"), ("grasped", END)]:
    sg.add_edge(a, b)
sg.set_on_error("failed")
sg.set_outputs(ee_pose_at_grasp=Ref("observe_at_grasp.arms.0.ee_pose"))

def _held(w, o):
    b = w.held_body()
    return b is not None and "pudding" in b.name

def _grasp_diag(w, o):
    p = w.body("chocolate_pudding_1_main")
    hb = w.held_body()
    return {"pudding": [float(v) for v in p.position], "ee": [float(v) for v in w.robot().ee_position],
            "gripper": float(w.robot().gripper_open_fraction), "held": None if hb is None else hb.name,
            "contacts": sorted(p.contacts)[:8]}

sg.add_checkpoint("pudding_held", _held, diagnostics=_grasp_diag, validate=True,
                  rationale="after the lift the pudding is in contact with the gripper")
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
