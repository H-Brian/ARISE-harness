from gap.runtime.verify.checkpoints import Checkpoint


def _b(w, name):
    for n in (name, name + "_main"):
        if w.has_body(n):
            return w.body(n)
    return w.body(name)


CHECKPOINTS = [
    Checkpoint(
        name="bowl_1_on_plate",
        subgraph="place",
        predicate=lambda w: (_b(w, "akita_black_bowl_1").xy_distance_to(_b(w, "plate_1")) < 0.04
                             and not _b(w, "akita_black_bowl_1").is_grasped()),
        diagnostics_fn=lambda w: {"xy_dist": float(_b(w, "akita_black_bowl_1").xy_distance_to(_b(w, "plate_1"))),
                                  "bowl_z": float(_b(w, "akita_black_bowl_1").position[2])},
        rationale="akita_black_bowl_1 was released with its centre within 4 cm of the plate_1 centre",
        validate=True,
    ),
]
