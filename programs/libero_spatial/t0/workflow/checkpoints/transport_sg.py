"""Diagnostic postcondition for transport_sg (ground truth; never routes the graph)."""
from gap.runtime.verify import Checkpoint


def _on(world) -> bool:
    return world.body("akita_black_bowl_1").is_on(world.body("plate_1"))


def _diag(world) -> dict:
    b, p = world.body("akita_black_bowl_1"), world.body("plate_1")
    return {"xy_dist": b.xy_distance_to(p), "dx": float(b.x - p.x), "dy": float(b.y - p.y), "bowl_z": b.z, "plate_z": p.z, "bowl_contacts": sorted(b.contacts)}


CHECKPOINTS = [
    Checkpoint(name="bowl_1_on_plate", subgraph="transport_sg", predicate=_on,
               rationale="After release and retreat the bowl rests on the plate.",
               validate=True, diagnostics_fn=_diag),
]
