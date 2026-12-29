from gap.runtime.verify import Checkpoint
# shared helpers inlined into each checkpoint module by build.py
import numpy as np
BASE = np.zeros(3)  # World snapshot is already in the connector frame


def _find(world, key):
    for n in world.body_names():
        if n == key:
            return world.body(n)
    for n in world.body_names():
        if n.startswith(key):
            return world.body(n)
    return None


def _pos(world, key):
    b = _find(world, key)
    return None if b is None else (np.asarray(b.position, float) - BASE)



def _pred(world):
    b, p = _find(world, "akita_black_bowl_1"), _find(world, "plate_1")
    return bool(b is not None and p is not None and b.is_on(p))


def _diag(world):
    d = {}
    for k in ("akita_black_bowl_1", "plate_1"):
        p = _pos(world, k)
        d[k] = None if p is None else p.round(4).tolist()
    if d["akita_black_bowl_1"] and d["plate_1"]:
        d["xy_off"] = (np.array(d["akita_black_bowl_1"][:2]) - np.array(d["plate_1"][:2])).round(4).tolist()
    return d


CHECKPOINTS = [Checkpoint(name="bowl_on_plate", subgraph="place_on_plate", predicate=_pred, diagnostics_fn=_diag,
                          rationale="bowl rests on the plate after release", validate=True)]
