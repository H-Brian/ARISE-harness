"""Diagnostic postcondition checkpoints (evaluator-side, privileged; never routed on)."""
from gap.runtime.verify import Checkpoint as _Checkpoint


def _p(v):
    return [round(float(x), 4) for x in v]


def perceive_close(world, outputs):
    b = world.body("akita_black_bowl_1"); p = world.body("plate_1")
    bc = outputs.get("bowl_center") or {}; pc = outputs.get("plate_center") or {}
    eb = ((bc["x"] - b.x) ** 2 + (bc["y"] - b.y) ** 2) ** 0.5
    ep = ((pc["x"] - p.x) ** 2 + (pc["y"] - p.y) ** 2) ** 0.5
    return eb < 0.01 and ep < 0.015


def perceive_diag(world, outputs):
    b = world.body("akita_black_bowl_1"); p = world.body("plate_1")
    bc = outputs.get("bowl_center") or {}; pc = outputs.get("plate_center") or {}
    return {"bowl_true": _p(b.position), "bowl_top_true": float(b.top_z), "plate_true": _p(p.position),
            "plate_top_true": float(p.top_z),
            "bowl_err_xy": [bc.get("x", 0) - b.x, bc.get("y", 0) - b.y], "bowl_top_err": bc.get("z", 0) - float(b.top_z),
            "plate_err_xy": [pc.get("x", 0) - p.x, pc.get("y", 0) - p.y], "plate_top_err": pc.get("z", 0) - float(p.top_z)}


def bowl_held(world):
    return bool(world.body("akita_black_bowl_1").is_grasped)


def bowl_diag(world):
    b = world.body("akita_black_bowl_1")
    names = world.body_names()
    fing = {n: _p(world.body(n).position) for n in names if "finger" in n or "gripper0" in n or "hand" in n}
    r = world.robot()
    return {"fingers": fing, "ee": _p(r.ee_position) if r else None, "grip": r.gripper_open_fraction if r else None, "n_names": len(names), "names": [n for n in names if "robot" not in n][:40],"bowl_pos": _p(b.position), "bowl_quat": _p(b.quaternion_wxyz), "contacts": sorted(b.contacts)[:12]}


def bowl_on_plate(world):
    return bool(world.body("akita_black_bowl_1").is_on(world.body("plate_1")))


def place_diag(world):
    b = world.body("akita_black_bowl_1"); p = world.body("plate_1")
    return {"bowl_pos": _p(b.position), "bowl_quat": _p(b.quaternion_wxyz), "plate_pos": _p(p.position),
            "contacts": sorted(b.contacts)[:12]}


CHECKS = {
    "perceive_scene": [("perception_close_to_truth", perceive_close, perceive_diag)],
    "grasp_bowl": [("bowl_held", bowl_held, bowl_diag)],
    "place_on_plate": [("bowl_on_plate", bowl_on_plate, place_diag)],
}


def checkpoints_for(sg):
    return [_Checkpoint(name=n, subgraph=sg, predicate=f, diagnostics_fn=d, validate=True) for n, f, d in CHECKS[sg]]


CHECKPOINTS = checkpoints_for('place_on_plate')
