from gap.runtime.verify.checkpoints import Checkpoint

BURNER_FROM_ROOT_X = 0.15  # World resolves the burner name to the stove root


def _dxy(w):
    b = w.body("akita_black_bowl_1").position
    s = w.body("flat_stove_1_burner").position
    return float(b[0] - s[0] - BURNER_FROM_ROOT_X), float(b[1] - s[1]), float(b[2])


CHECKPOINTS = [
    Checkpoint(name="verdict_matches_truth", subgraph="verify_placement",
               predicate=lambda w: max(abs(v) for v in _dxy(w)[:2]) < 0.03 and _dxy(w)[2] < 0.02,
               diagnostics_fn=lambda w: {"bowl_minus_burner_xy_and_bowl_z": list(_dxy(w))},
               rationale="when this subgraph says on_stove, the bowl truly rests within 30 mm of the burner centre", validate=True),
]
