from gap.runtime.verify.checkpoints import Checkpoint

BASE = (0.0, 0.0, 0.0)  # the World snapshot is already in the connector (robot-base) frame
# World resolves 'flat_stove_1_burner' to the stove root (flat_stove_1_base); the
# burner/cook-region sits +0.15 m along x from it (briefing: base x -0.41, burner x -0.26).
BURNER_FROM_ROOT = (0.15, 0.0, 0.0)


def _gt(w, name):
    p = w.body(name).position
    return [float(p[0]) - BASE[0], float(p[1]) - BASE[1], float(p[2]) - BASE[2]]


def _bowl_err(w, o):
    g = _gt(w, "akita_black_bowl_1")
    c = o["bowl_center"]
    return ((c["x"] - g[0]) ** 2 + (c["y"] - g[1]) ** 2) ** 0.5


def _burner(w):
    g = _gt(w, "flat_stove_1_burner")
    return [g[0] + BURNER_FROM_ROOT[0], g[1] + BURNER_FROM_ROOT[1], g[2]]


def _stove_err(w, o):
    g = _burner(w)
    c = o["stove_center"]
    return ((c["x"] - g[0]) ** 2 + (c["y"] - g[1]) ** 2) ** 0.5


def _diag(w, o):
    d = {"bowl_err": _bowl_err(w, o), "stove_err": _stove_err(w, o), "bowl_gt": _gt(w, "akita_black_bowl_1"), "bowl_pc": [o["bowl_center"]["x"], o["bowl_center"]["y"], o["bowl_center"]["z"]]}
    try:
        d["stove_gt"] = _burner(w)
    except Exception as e:  # noqa
        d["stove_gt_err"] = repr(e)
    d["stove_pc"] = [o["stove_center"]["x"], o["stove_center"]["y"], o["stove_center"]["z"]]
    return d


CHECKPOINTS = [
    Checkpoint(name="bowl_localized", subgraph="perceive_scene",
               predicate=lambda w, o: _bowl_err(w, o) < 0.01, diagnostics_fn=_diag,
               rationale="perceived bowl centre within 10 mm (XY) of the true bowl body", validate=True),
    Checkpoint(name="stove_localized", subgraph="perceive_scene",
               predicate=lambda w, o: _stove_err(w, o) < 0.01, diagnostics_fn=_diag,
               rationale="perceived burner-plate centre within 10 mm (XY) of the true burner body", validate=True),
]
