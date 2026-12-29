"""Diagnostic checkpoint (evaluator-side only): did the knob really turn?

Reads the privileged articulation at subgraph exit purely for scoring and
debugging; nothing here feeds back into the graph.
"""
from gap.runtime.verify import Checkpoint as _Checkpoint


def _joint(world):
    for name in world.articulation_names():
        if "button" in name and "stove" in name:
            return world.articulation(name)
    return None


def _on(world):
    a = _joint(world)
    return a is not None and a.progress >= 0.25


def _diag(world):
    a = _joint(world)
    if a is None:
        return {"articulations": world.articulation_names()}
    return {"name": a.name, "position": float(a.position), "progress": float(a.progress),
            "lower": float(a.lower), "upper": float(a.upper)}


CHECKPOINTS = [
    _Checkpoint(name="knob_turned", subgraph="verify_turn", predicate=_on, diagnostics_fn=_diag,
                rationale="the stove knob travelled past the turn-on angle", validate=True, weight=1.0),
]
