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



def _pred(world, outputs):
    bowl = _pos(world, "akita_black_bowl_1")
    o = (outputs or {}).get("bowl_obb") or {}
    if bowl is None or not o:
        return False
    c = np.array([o["center"]["x"], o["center"]["y"]])
    return bool(np.linalg.norm(c - bowl[:2]) < 0.01)


def _diag(world, outputs):
    d = {}
    for k in ("akita_black_bowl_1", "akita_black_bowl_2", "plate_1", "glazed_rim_porcelain_ramekin_1"):
        p = _pos(world, k)
        d[k] = None if p is None else p.round(4).tolist()
    o = (outputs or {})
    try:
        bc = np.array([o["bowl_obb"]["center"]["x"], o["bowl_obb"]["center"]["y"]])
        pc = np.array([o["plate_obb"]["center"]["x"], o["plate_obb"]["center"]["y"]])
        d["bowl_err"] = (bc - np.array(d["akita_black_bowl_1"][:2])).round(4).tolist()
        d["plate_err"] = (pc - np.array(d["plate_1"][:2])).round(4).tolist()
    except Exception as e:  # noqa
        d["err"] = repr(e)
    d["names"] = [n for n in world.body_names() if "gripper" in n or "bowl" in n or "plate" in n][:40]
    return d


CHECKPOINTS = [Checkpoint(name="bowl_located", subgraph="perceive_scene", predicate=_pred,
                          diagnostics_fn=_diag, rationale="perceived bowl centre within 1 cm of akita_black_bowl_1",
                          validate=True)]
