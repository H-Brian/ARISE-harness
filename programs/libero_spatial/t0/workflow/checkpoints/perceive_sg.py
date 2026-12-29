"""Diagnostic for perceive_sg: records the true scene layout so perception errors can be
measured offline (ground truth; never routes the graph and is not a policy input)."""
from gap.runtime.verify import Checkpoint

NAMES = ("akita_black_bowl_1", "akita_black_bowl_2", "plate_1", "glazed_rim_porcelain_ramekin_1")


def _always(world) -> bool:
    return True


def _diag(world) -> dict:
    out = {}
    for n in NAMES:
        b = world.body(n)
        out[n] = [float(b.x), float(b.y), float(b.z), float(b.top_z)]
    return out


CHECKPOINTS = [
    Checkpoint(name="scene_truth", subgraph="perceive_sg", predicate=_always,
               rationale="Record the true object layout next to the perceived one.",
               validate=True, diagnostics_fn=_diag),
]
