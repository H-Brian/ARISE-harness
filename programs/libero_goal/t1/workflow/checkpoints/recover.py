from gap.runtime.verify.checkpoints import Checkpoint

CHECKPOINTS = [
    Checkpoint(name="hand_open_and_clear", subgraph="recover",
               predicate=lambda w: (not w.body("akita_black_bowl_1").is_grasped()) and w.robot().ee_position[2] > 0.2,
               diagnostics_fn=lambda w: {"ee": [float(v) for v in w.robot().ee_position],
                                         "bowl": [float(v) for v in w.body("akita_black_bowl_1").position]},
               rationale="after backing off the hand holds nothing and is above the scene for a fresh look", validate=True),
]
