"""Diagnostic checkpoints for perceive_scene: perceived milk/basket vs privileged truth."""
from __future__ import annotations
import numpy as np
from gap.runtime.verify import Checkpoint

BASE = np.zeros(3)  # checkpoint World is already in the graph (robot-base) frame


def _err(w, o, body, key):
    b = w.body(body)
    c = o[key]
    est = np.array([c["x"], c["y"]]) + BASE[:2]
    return float(np.linalg.norm(est - np.asarray(b.position)[:2])), [float(v) for v in b.position], [float(v) for v in est]


def _diag(w, o):
    out = {}
    for body, key in (("milk_1", "milk_center"), ("basket_1", "basket_center")):
        try:
            e, truth, est = _err(w, o, body, key)
            out[body] = {"xy_err_m": e, "truth": truth, "est_world": est}
        except Exception as exc:  # noqa: BLE001
            out[body] = repr(exc)
    return out


CHECKPOINTS = [
    Checkpoint(name="milk_localized", subgraph="perceive_scene",
               predicate=lambda w, o: _err(w, o, "milk_1", "milk_center")[0] < 0.012,
               diagnostics_fn=_diag, rationale="perceived carton centre within 12 mm of truth", validate=True),
    Checkpoint(name="basket_localized", subgraph="perceive_scene",
               predicate=lambda w, o: _err(w, o, "basket_1", "basket_center")[0] < 0.025,
               diagnostics_fn=_diag, rationale="perceived basket centre within 25 mm of truth", validate=True),
]
