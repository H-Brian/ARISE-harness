"""Privileged-state checkpoint diagnostics (evaluator-side only; never graph dataflow)."""
from __future__ import annotations
import numpy as np
from gap.runtime.verify import Checkpoint as _Checkpoint


def _b(world, *names):
    for n in names:
        if world.has_body(n):
            return world.body(n)
    for n in world.body_names():
        if any(n.startswith(x) for x in names):
            return world.body(n)
    return None


def _region(world):
    try:
        return world.region("main_table_stove_front_region")
    except Exception:
        for n in world.region_names():
            if "stove_front" in n:
                return world.region(n)
    return None


def _r(v):
    return [round(float(x), 4) for x in np.asarray(v).ravel()]


def diag(world):
    out = {}
    for key, names in {"plate": ("plate_1", "plate_1_main"), "cheese": ("cream_cheese_1", "cream_cheese_1_main"),
                       "stove": ("flat_stove_1", "flat_stove_1_main"), "bowl": ("akita_black_bowl_1",),
                       "tip1": ("gripper0_finger_joint1_tip",)}.items():
        b = _b(world, *names)
        if b is not None:
            out[key] = _r(b.position)
            out[key + "_aabb"] = _r(np.concatenate([b.aabb_lower, b.aabb_upper]))
    reg = _region(world)
    if reg is not None:
        out["region_pos"] = _r(reg.position)
        out["region_aabb"] = _r(np.concatenate([reg.aabb_lower, reg.aabb_upper]))
    try:
        out["ee"] = _r(world.robot().ee_position)
    except Exception:
        pass
    if "region_pos" not in out:
        out["regions"] = world.region_names()
    return out


def plate_in_region(world):
    reg = _region(world)
    p = _b(world, "plate_1", "plate_1_main")
    if reg is None or p is None:
        return False
    return bool(np.all(p.position[:2] > reg.aabb_lower[:2]) and np.all(p.position[:2] < reg.aabb_upper[:2]))


def always_true(world):
    return True


def make(subgraph, name, predicate, rationale):
    return _Checkpoint(name=name, subgraph=subgraph, predicate=predicate, diagnostics_fn=diag,
                       rationale=rationale, validate=True, weight=1.0)


CHECKPOINTS = [make('correct_plate', 'plate_in_goal_after_correction', plate_in_region, 'plate centre inside the stove-front region')]
