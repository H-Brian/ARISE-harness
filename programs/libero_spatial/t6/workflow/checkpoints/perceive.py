from gap.runtime.verify.checkpoints import Checkpoint


def _b(w, name):
    for n in (name, name + "_main"):
        if w.has_body(n):
            return w.body(n)
    return w.body(name)


def _err(w, o, key, body):
    if not o.get(key):
        return 9.0
    p = _b(w, body).position  # the World snapshot is in the robot-base frame, like the outputs
    return ((o[key]["x"] - p[0]) ** 2 + (o[key]["y"] - p[1]) ** 2) ** 0.5


CHECKPOINTS = [
    Checkpoint(
        name="bowl_1_localized",
        subgraph="perceive",
        predicate=lambda w, o: _err(w, o, "bowl", "akita_black_bowl_1") < 0.015,
        diagnostics_fn=lambda w, o: {"bowl_xy_err_m": _err(w, o, "bowl", "akita_black_bowl_1"),
                                     "plate_xy_err_m": _err(w, o, "plate", "plate_1")},
        rationale="vision picked akita_black_bowl_1 (the bowl next to the cookie box) and its centre is within 1.5 cm",
        validate=True,
    ),
    Checkpoint(
        name="plate_localized",
        subgraph="perceive",
        predicate=lambda w, o: _err(w, o, "plate", "plate_1") < 0.02,
        rationale="vision plate centre within 2 cm of plate_1",
        validate=True,
    ),
]
