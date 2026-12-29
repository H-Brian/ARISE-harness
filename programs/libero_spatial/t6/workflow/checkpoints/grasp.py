from gap.runtime.verify.checkpoints import Checkpoint


def _b(w, name):
    for n in (name, name + "_main"):
        if w.has_body(n):
            return w.body(n)
    return w.body(name)


CHECKPOINTS = [
    Checkpoint(
        name="bowl_1_held",
        subgraph="grasp",
        predicate=lambda w: _b(w, "akita_black_bowl_1").is_grasped(),
        diagnostics_fn=lambda w: {"bowl_z": float(_b(w, "akita_black_bowl_1").position[2]),
                                  "gripper_open_fraction": float(w.robot().gripper_open_fraction)},
        rationale="after the grasp subgraph the robot is in contact with akita_black_bowl_1 (on the held exit)",
        validate=True,
    ),
]
