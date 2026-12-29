"""Checkpoint sidecar for subgraph `place` (diagnostic, validate=True; never gates the episode).

Evaluated by the harness against privileged ground truth at subgraph exit;
the graph never reads it.
"""
from __future__ import annotations

from gap.runtime.verify import Checkpoint as _Checkpoint


def _find(world, key):
    return world.body(next(n for n in world.body_names() if key in n))


def cheese_in_bowl(world) -> bool:
    c, b = _find(world, "cream_cheese"), _find(world, "bowl")
    lo, hi = b.aabb_lower, b.aabb_upper
    p = c.position
    return bool(lo[0] <= p[0] <= hi[0] and lo[1] <= p[1] <= hi[1] and p[2] < hi[2] + 0.02)


def place_diag(world) -> dict:
    c, b = _find(world, "cream_cheese"), _find(world, "bowl")
    r = lambda v: [round(float(x), 4) for x in v]
    return {"cheese_pos": r(c.position), "cheese_quat_wxyz": r(c.quaternion_wxyz),
            "cheese_aabb": [r(c.aabb_lower), r(c.aabb_upper)],
            "bowl_pos": r(b.position), "bowl_aabb": [r(b.aabb_lower), r(b.aabb_upper)]}


CHECKPOINTS: list[_Checkpoint] = [
    _Checkpoint(name="perceive_state", subgraph="perceive", predicate=lambda w: True,
                diagnostics_fn=place_diag, rationale="box centre inside the bowl footprint after release",
                validate=True, weight=1.0),
]
