from gap.runtime.verify.checkpoints import Checkpoint


def _b(w, name):
    for n in (name, name + "_main"):
        if w.has_body(n):
            return w.body(n)
    return w.body(name)


CHECKPOINTS = [
    Checkpoint(
        name="gripper_open_after_miss",
        subgraph="recover",
        predicate=lambda w: w.robot().gripper_open_fraction > 0.5,
        rationale="the recovery opened the jaws before re-perceiving",
        validate=True,
    ),
]
