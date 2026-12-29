"""Postcondition for place_bowl: bowl resting on the plate (diagnostic only; success is LIBERO's predicate)."""
from gap.runtime.verify import Checkpoint

BOWL, PLATE = "akita_black_bowl_1", "plate_1"


def _on(w):
    return bool(w.body(BOWL).is_on(w.body(PLATE), tol_m=0.02))


def _diag(w):
    b, p = w.body(BOWL), w.body(PLATE)
    return {"bowl_xyz": [round(b.x, 4), round(b.y, 4), round(b.z, 4)], "plate_xyz": [round(p.x, 4), round(p.y, 4), round(p.z, 4)],
            "dxy": [round(b.x - p.x, 4), round(b.y - p.y, 4)], "bowl_bottom": round(b.bottom_z, 4), "plate_top": round(p.top_z, 4),
            "grasped": bool(b.is_grasped), "contacts": sorted(list(getattr(b, "contacts", []) or []))[:12]}


CHECKPOINTS = [Checkpoint(name="bowl_on_plate", subgraph="place_bowl", predicate=_on, diagnostics_fn=_diag,
                          rationale="bowl released onto the plate", validate=True)]
