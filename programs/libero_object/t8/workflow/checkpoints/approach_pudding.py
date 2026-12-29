"""Auto-generated checkpoint sidecar for subgraph `approach_pudding`.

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

sg = Subgraph(name="approach_pudding", skill="generic")
sg.add_input("pudding_xy", type_name="Vec3")
sg.add_input("pudding_axis_deg", type_name="float")
sg.add_node("open", type="tool", tool="robot.open_gripper", inputs={"settle_steps": 4})
sg.add_node("hover", type="script", script=SCRIPTS["hover_over_target"],
            inputs={"target_xy": Ref("in.pudding_xy"), "long_axis_deg": Ref("in.pudding_axis_deg"),
                    "hover_z": 0.22, "yaw_ref_deg": -90.0})
sg.add_node("look", type="tool", tool="robot.get_observation")
sg.add_node("refine", type="script", script=SCRIPTS["refine_target"],
            inputs={"cameras": Ref("look.cameras"), "arms": Ref("look.arms"),
                    "coarse_xy": Ref("in.pudding_xy"), "theta": Ref("hover.theta"), "hover_z": 0.22,
                    "grip_below_top": GRIP_BELOW_TOP})
sg.add_node("descend", type="script", script=SCRIPTS["descend_to_grasp"],
            inputs={"grasp_pose": Ref("refine.grasp_pose"), "pre_grasp_pose": Ref("refine.pre_grasp_pose")})
sg.add_exit("at_grasp")
for a, b in [(START, "open"), ("open", "hover"), ("hover", "look"), ("look", "refine"),
             ("refine", "descend"), ("descend", "at_grasp"), ("at_grasp", END)]:
    sg.add_edge(a, b)
sg.set_on_error("failed")
sg.set_outputs(target_obb=Ref("refine.target_obb"), grasp_pose=Ref("refine.grasp_pose"))

def _straddle(w, o):
    p = w.body("chocolate_pudding_1_main")
    e = w.robot().ee_position
    return bool(abs(e[0] - p.position[0]) < 0.01 and abs(e[1] - p.position[1]) < 0.01 and abs(e[2] - p.position[2]) < 0.012)

def _approach_diag(w, o):
    p = w.body("chocolate_pudding_1_main")
    return {"pudding": [float(v) for v in p.position], "pudding_quat": [float(v) for v in p.quaternion_wxyz],
            "ee": [float(v) for v in w.robot().ee_position], "ee_quat": [float(v) for v in w.robot().ee_quaternion_wxyz],
            "gripper": float(w.robot().gripper_open_fraction),
            "pudding_contacts": sorted(p.contacts),
            "touching_robot": {n: sorted(c for c in w.body(n).contacts if "gripper" in c or "robot" in c)
                               for n in w.body_names()}}

sg.add_checkpoint("pinch_around_pudding", _straddle, diagnostics=_approach_diag, validate=True,
                  rationale="grip site within 1 cm of the pudding centre before closing")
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
