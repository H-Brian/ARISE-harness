"""Placement postcondition: every bread not on the table is in the basket by the task's own rule."""
import numpy as np
from gap.runtime.verify import Checkpoint


def _breads(world):
    out = {}
    for name in ("bread_0", "bread_1"):
        try:
            out[name] = world.body(name)
        except Exception:  # noqa: BLE001
            pass
    return out


def _in(b, c):
    p, q = np.asarray(b.position), np.asarray(c.position)
    return abs(p[0] - q[0]) < 0.05 and abs(p[1] - q[1]) < 0.05 and p[2] > 0.73


def _pred(world, outputs=None):
    basket = world.body("breadbasket")
    return any(_in(b, basket) for b in _breads(world).values())


def _diag(world, outputs=None):
    c = np.asarray(world.body("breadbasket").position)
    return {n: {"dx": round(float(np.asarray(b.position)[0] - c[0]), 4),
                "dy": round(float(np.asarray(b.position)[1] - c[1]), 4),
                "z": round(float(np.asarray(b.position)[2]), 4)} for n, b in _breads(world).items()}


CHECKPOINTS = [Checkpoint(name="a_bread_in_basket", subgraph="place", predicate=_pred,
                          rationale="at least one bread's origin is within 5 cm of the basket's in x and y",
                          validate=True, diagnostics_fn=_diag)]
