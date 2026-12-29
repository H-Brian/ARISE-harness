from gap.runtime.verify.checkpoints import Checkpoint

BURNER_FROM_ROOT_X = 0.15  # World resolves the burner name to the stove root; burner is +0.15 m in x


def _dxy(w):
    b = w.body("akita_black_bowl_1").position
    s = w.body("flat_stove_1_burner").position
    return float(b[0] - s[0] - BURNER_FROM_ROOT_X), float(b[1] - s[1])


def _diag(w):
    b = w.body("akita_black_bowl_1")
    d = {"bowl_pos_world": [float(v) for v in b.position]}
    try:
        s = w.body("flat_stove_1_burner")
        d["stove_root"] = [float(v) for v in s.position]
        d["dxy"] = list(_dxy(w))
    except Exception as e:  # noqa
        d["err"] = repr(e)
    return d


CHECKPOINTS = [
    Checkpoint(name="bowl_on_burner", subgraph="place_on_stove",
               predicate=lambda w: (max(abs(v) for v in _dxy(w)) < 0.03 and not w.body("akita_black_bowl_1").is_grasped()),
               diagnostics_fn=_diag,
               rationale="the released bowl rests within 30 mm (XY) of the burner centre", validate=True),
]
