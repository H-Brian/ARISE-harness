"""Diagnostic (ground-truth) checkpoint: after grasp_sg the target bowl is held."""
from gap.runtime.verify import Checkpoint


def _held(world) -> bool:
    return world.body("akita_black_bowl_1").is_grasped()


def _diag(world) -> dict:
    b = world.body("akita_black_bowl_1")
    return {"bowl_pos": [round(float(v), 4) for v in b.position], "contacts": sorted(b.contacts),
            "other_bowl_grasped": world.body("akita_black_bowl_2").is_grasped()}


CHECKPOINTS = [Checkpoint(name="target_bowl_held", subgraph="grasp_sg", predicate=_held,
                          rationale="The jaws closed on the bowl next to the ramekin.",
                          validate=True, diagnostics_fn=_diag)]
