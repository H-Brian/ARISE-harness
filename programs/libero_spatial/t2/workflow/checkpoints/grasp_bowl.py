"""Postcondition for grasp_bowl: the table-centre bowl is in the hand and off the table (diagnostic only)."""
from gap.runtime.verify import Checkpoint

BOWL = "akita_black_bowl_1"
Z_REST = -0.0136  # bowl body z resting on the table (robot-base frame)


def _held(w):
    b = w.body(BOWL)
    return bool(b.is_grasped) and (b.z - Z_REST) > 0.03


def _diag(w):
    b = w.body(BOWL)
    return {"bowl_xyz": [round(b.x, 4), round(b.y, 4), round(b.z, 4)], "lift_m": round(b.z - Z_REST, 4),
            "grasped": bool(b.is_grasped), "contacts": sorted(list(getattr(b, "contacts", []) or []))[:12]}


CHECKPOINTS = [Checkpoint(name="bowl_held", subgraph="grasp_bowl", predicate=_held, diagnostics_fn=_diag,
                          rationale="rim grasp closed on the bowl and lifted it", validate=True)]
