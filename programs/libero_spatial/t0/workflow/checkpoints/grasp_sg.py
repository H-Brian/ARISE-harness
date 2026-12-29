"""Diagnostic postcondition for grasp_sg (ground truth; never routes the graph)."""
from gap.runtime.verify import Checkpoint


def _held(world) -> bool:
    return world.body("akita_black_bowl_1").is_grasped()


def _diag(world) -> dict:
    b = world.body("akita_black_bowl_1")
    held = world.held_body()
    return {"bowl_1_z": b.z, "held_body": held.name if held is not None else None,
            "bowl_1_contacts": sorted(b.contacts)}


CHECKPOINTS = [
    Checkpoint(name="bowl_1_held", subgraph="grasp_sg", predicate=_held,
               rationale="After the lift the gripper must hold akita_black_bowl_1 (the bowl between plate "
                         "and ramekin), not the other bowl and not nothing.",
               validate=True, diagnostics_fn=_diag),
]
