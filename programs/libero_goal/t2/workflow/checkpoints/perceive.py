"""Debug-only checkpoint: compare the vision estimates with the evaluator's ground truth."""
import numpy as np
from gap.runtime.verify.checkpoints import Checkpoint


def _diag(world, outputs):
    b = world.body("wine_bottle_1")
    d = {"bottle_gt": [round(float(v), 4) for v in b.position],
         "bottle_aabb": [[round(float(v), 4) for v in b.aabb_lower], [round(float(v), 4) for v in b.aabb_upper]]}
    try:
        c = world.body("wooden_cabinet_1")
        d["cabinet_gt"] = [round(float(v), 4) for v in c.position]
        d["cabinet_aabb"] = [[round(float(v), 4) for v in c.aabb_lower], [round(float(v), 4) for v in c.aabb_upper]]
    except Exception as e:  # noqa: BLE001
        d["cabinet_err"] = str(e)[:300]
    xy = outputs.get("bottle_xy")
    if xy is not None:
        d["bottle_xy_err_mm"] = [round(1000 * (float(xy[0]) - float(b.position[0])), 1),
                                 round(1000 * (float(xy[1]) - float(b.position[1])), 1)]
    d["outputs"] = {k: v for k, v in outputs.items() if k != "bottle_obb"}
    return d


def _pred(world, outputs):
    b = world.body("wine_bottle_1")
    xy = outputs.get("bottle_xy")
    return xy is not None and float(np.hypot(xy[0] - b.position[0], xy[1] - b.position[1])) < 0.01


CHECKPOINTS = [Checkpoint(name="bottle_localized", subgraph="perceive", predicate=_pred,
                          rationale="vision bottle axis within 1 cm of truth", validate=True,
                          diagnostics_fn=_diag)]
