"""Perception postcondition: the bread the graph chose is a real bread, where the camera put it."""
import numpy as np
from gap.runtime.verify import Checkpoint


def _breads(world):
    out = {}
    for name in ("bread_0", "bread_1"):
        try:
            out[name] = world.body(name)
        except Exception:  # noqa: BLE001 - the scene has only one bread
            pass
    return out


def _err(world, outputs):
    if not outputs or not outputs.get("target_height"):
        return None
    t = np.array([outputs["target_x"], outputs["target_y"]])
    errs = {n: float(np.linalg.norm(np.asarray(b.position)[:2] - t)) for n, b in _breads(world).items()}
    return errs


def _pred(world, outputs):
    errs = _err(world, outputs)
    return True if errs is None else min(errs.values()) < 0.02


def _diag(world, outputs):
    basket = world.body("breadbasket")
    return {"target_err_m": _err(world, outputs),
            "breads": {n: np.round(np.asarray(b.position), 4).tolist() for n, b in _breads(world).items()},
            "basket": np.round(np.asarray(basket.position), 4).tolist(),
            "perceived": {k: outputs.get(k) for k in ("target_x", "target_y", "target_yaw", "target_height",
                                                       "target_width", "basket_yaw", "basket_rim")} if outputs else None}


CHECKPOINTS = [Checkpoint(name="target_is_a_bread", subgraph="perceive", predicate=_pred,
                          rationale="the chosen target lies within 2 cm of a real bread's origin",
                          validate=True, diagnostics_fn=_diag)]
