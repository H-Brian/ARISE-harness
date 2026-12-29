from gap.runtime.verify import Checkpoint


def _safe(fn):
    try:
        return fn()
    except Exception as e:  # diagnostics must never raise
        return f"ERR {e!r}"


def _art(world, name):
    a = world.articulation(name)
    d = {}
    for k in dir(a):
        if k.startswith("_"):
            continue
        v = getattr(a, k)
        if callable(v):
            continue
        d[k] = v if isinstance(v, (int, float, str, bool, type(None), list, tuple)) else repr(v)
    return d


def _bowl(world):
    b = world.body("akita_black_bowl_1")
    return {"name": b.name, "x": b.x, "y": b.y, "z": b.z, "grasped": _safe(b.is_grasped)}


def _region(world):
    r = world.region("wooden_cabinet_1_top_region")
    return {k: _safe(lambda k=k: getattr(r, k)) for k in ("x", "y", "z", "name")}


def _diag(world):
    return {
        "articulations": _safe(lambda: list(world.articulation_names())),
        "top_drawer": _safe(lambda: _art(world, "wooden_cabinet_1_top_level")),
        "bowl": _safe(lambda: _bowl(world)),
        "region": _safe(lambda: _region(world)),
        "regions": _safe(lambda: list(world.region_names())[:20]),
        "held": _safe(lambda: getattr(world.held_body(), "name", None)),
        "bowl_in_region": _safe(lambda: world.body("akita_black_bowl_1").is_in(world.region("wooden_cabinet_1_top_region"))),
    }




def _staged(world) -> bool:
    b = world.body("akita_black_bowl_1")
    return float(b.z) < 0.0 and float(b.x) < 0.56 and not b.is_grasped()


CHECKPOINTS = [Checkpoint(name="bowl_parked", subgraph="stage_sg", predicate=_staged,
                          rationale="The bowl must rest upright on the table, clear of the drawer's sweep, while the drawer is opened.",
                          validate=True, diagnostics_fn=_diag)]
