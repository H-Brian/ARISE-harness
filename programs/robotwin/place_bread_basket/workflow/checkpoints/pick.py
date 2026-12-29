"""Grasp postcondition: some bread is lifted clear of the table."""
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


def _pred(world, outputs=None):
    return any(float(np.asarray(b.position)[2]) > 0.79 for b in _breads(world).values())


def _diag(world, outputs=None):
    return {"breads": {n: np.round(np.asarray(b.position), 4).tolist() for n, b in _breads(world).items()}}


CHECKPOINTS = [Checkpoint(name="bread_lifted", subgraph="pick", predicate=_pred,
                          rationale="a bread origin is more than 5 cm above the table after the lift",
                          validate=True, diagnostics_fn=_diag)]
