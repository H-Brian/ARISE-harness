from gap.runtime.verify.checkpoints import Checkpoint

BASE = (-0.66, 0.0, 0.912)


def _diag(w):
    b = w.body("akita_black_bowl_1")
    return {"bowl_z": float(b.position[2]), "bowl_pos": [float(v) for v in b.position],
            "grip_site": [float(v) for v in w.robot().ee_position], "grasped": bool(b.is_grasped())}


CHECKPOINTS = [
    Checkpoint(name="bowl_lifted_in_hand", subgraph="grasp_bowl",
               predicate=lambda w: w.body("akita_black_bowl_1").is_grasped() and w.body("akita_black_bowl_1").position[2] > 0.03,
               diagnostics_fn=_diag,
               rationale="the bowl is in contact with the gripper and its base is raised over 4 cm above the table (z>0.03 in the base frame)", validate=True),
]
