"""Auto-generated checkpoint sidecar for subgraph `perceive_scene`.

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

sg = Subgraph(name="perceive_scene", skill="perceiving-objects-by-height")
sg.add_node("observe", type="tool", tool="robot.get_observation")
sg.add_node("find_basket", type="script", script=SCRIPTS["perceive_by_height"],
            inputs={"observation": Ref("observe"), "camera_name": "agentview",
                    "min_height_m": 0.03, "max_height_m": 0.25, "min_points": 300,
                    "max_footprint_m": 0.30, "select": "largest"})
sg.add_node("locate", type="script", script=SCRIPTS["perceive_scene"],
            inputs={"cameras": Ref("observe.cameras"), "basket": Ref("find_basket")})
sg.add_exit("found")
sg.add_edge(START, "observe")
sg.add_edge("observe", "find_basket")
sg.add_edge("find_basket", "locate")
sg.add_edge("locate", "found")
sg.add_edge("found", END)
sg.set_on_error("not_found")
sg.set_outputs(basket_obb=Ref("locate.basket_obb"), basket_center=Ref("locate.basket_center"),
               basket_top_z=Ref("locate.basket_top_z"), pudding_xy=Ref("locate.pudding_xy"),
               pudding_axis_deg=Ref("locate.pudding_axis_deg"))


def _region(w):
    b = w.body("basket_1_main").position
    c = np.array([b[0], b[1], b[2] + 0.072])
    return c, c - np.array([0.061, 0.061, 0.080]), c + np.array([0.061, 0.061, 0.070])

def _scene_ok(w, o):
    p = w.body("chocolate_pudding_1_main").position
    b, _, _ = _region(w)
    ok = abs(o["pudding_xy"]["x"] - p[0]) < 0.02 and abs(o["pudding_xy"]["y"] - p[1]) < 0.02
    ok = ok and abs(o["basket_center"]["x"] - b[0]) < 0.03 and abs(o["basket_center"]["y"] - b[1]) < 0.03
    return bool(ok)

def _scene_diag(w, o):
    p = w.body("chocolate_pudding_1_main")
    c, lo, hi = _region(w)
    return {"pudding_true": [float(v) for v in p.position], "pudding_quat": [float(v) for v in p.quaternion_wxyz],
            "pudding_est": o.get("pudding_xy"), "region_center": [float(v) for v in c],
            "basket_est": o.get("basket_center"), "ee": [float(v) for v in w.robot().ee_position],
            "bodies": list(w.body_names())[:40], "regions": list(w.region_names())[:20]}

sg.add_checkpoint("scene_localized", _scene_ok, diagnostics=_scene_diag, validate=True,
                  rationale="perceived pudding within 2 cm and basket within 3 cm of truth")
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
