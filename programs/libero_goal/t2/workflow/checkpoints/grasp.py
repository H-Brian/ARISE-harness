"""Debug-only checkpoint: is the bottle lifted, and where are the fingertips vs the reported hand pose."""
from gap.runtime.verify.checkpoints import Checkpoint


def _diag(world, outputs):
    b = world.body("wine_bottle_1")
    d = {"bottle_pos": [round(float(v), 4) for v in b.position],
         "bottle_quat": [round(float(v), 4) for v in b.quaternion_wxyz],
         "contacts": sorted(b.contacts)[:10]}
    ss = world.sim_state or {}
    d["sim_keys"] = sorted(ss.keys())[:60]
    for k, v in ss.items():
        if any(t in k.lower() for t in ("finger", "eef", "grip", "tcp")):
            d[k] = str(v)[:300]
    for name in world.bodies:
        if name.startswith("gripper0") or "hand" in name or "eef" in name:
            bb = world.bodies[name]
            d["B:" + name] = [round(float(v), 4) for v in bb.position] + ["lo"] + [round(float(v), 4) for v in bb.aabb_lower] + ["hi"] + [round(float(v), 4) for v in bb.aabb_upper]
    d["body_names"] = list(world.bodies)[:80]
    rv = world.robot_view
    if rv is not None:
        d["robot"] = {k: str(getattr(rv, k))[:200] for k in dir(rv) if not k.startswith("_") and not callable(getattr(rv, k))}
    d["raw"] = {k: str(v)[:400] for k, v in (world.raw_contact_diagnostics or {}).items()}
    d["outputs"] = outputs
    return d


def _pred(world):
    return float(world.body("wine_bottle_1").position[2]) > 0.05


CHECKPOINTS = [Checkpoint(name="bottle_lifted", subgraph="grasp", predicate=_pred,
                          rationale="bottle base raised above the table", validate=True,
                          diagnostics_fn=_diag)]
