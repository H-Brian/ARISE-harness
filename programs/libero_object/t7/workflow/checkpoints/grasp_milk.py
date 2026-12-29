"""Diagnostic checkpoint for grasp_milk: the milk is lifted in the gripper."""
from __future__ import annotations
import numpy as np
from gap.runtime.verify import Checkpoint


def _short(x, depth=0):
    if isinstance(x, dict):
        if depth > 2:
            return f"dict[{len(x)}]"
        return {k: _short(v, depth + 1) for k, v in list(x.items())[:40]}
    if isinstance(x, (list, tuple)):
        if len(x) > 8:
            return f"list[{len(x)}]"
        return [_short(v, depth + 1) for v in x]
    if isinstance(x, np.ndarray):
        return np.round(x, 4).tolist() if x.size <= 16 else f"arr{x.shape}"
    if isinstance(x, float):
        return round(x, 4)
    return x


def _diag(w, o=None):
    b = w.body("milk_1")
    d = {"milk_pos": [float(v) for v in b.position], "milk_contacts": sorted(b.contacts)[:20],
         "milk_aabb": [np.round(b.aabb_lower, 4).tolist(), np.round(b.aabb_upper, 4).tolist()]}
    try:
        d["grasped"] = bool(b.is_grasped())
    except Exception as exc:  # noqa: BLE001
        d["grasped"] = repr(exc)
    ss = w.sim_state or {}
    d["sim_state_keys"] = list(ss.keys())[:50]
    for k in ("grasp_metrics", "derived", "fingertips", "robot_links", "eef"):
        if k in ss:
            d[k] = _short(ss[k])
    return d


CHECKPOINTS = [
    Checkpoint(name="milk_held", subgraph="grasp_milk",
               predicate=lambda w: w.body("milk_1").z > 0.12,
               diagnostics_fn=_diag, rationale="milk lifted off the floor", validate=True),
]
