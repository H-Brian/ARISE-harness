"""Postconditions of the locate subgraph: the camera's choice of arm agrees with the bottle's true side."""
from gap.runtime.verify import Checkpoint


def _out(o, k):
    try:
        return o.get(k) if isinstance(o, dict) else None
    except Exception:  # noqa: BLE001
        return None


def _side_ok(w, o=None):
    arm = _out(o, "arm_id")
    if arm is None:
        return True
    return (float(w.body("bottle").x) > 0) == (int(arm) == 1)


CHECKPOINTS = [
    Checkpoint(
        name="arm_matches_bottle_side",
        subgraph="locate",
        predicate=_side_ok,
        rationale="the arm chosen from the head camera must be the one on the bottle's side",
        validate=True,
        diagnostics_fn=lambda w, o=None: {"bottle_origin_x": float(w.body("bottle").x),
                                          "arm_id": _out(o, "arm_id"), "base_end": _out(o, "base_end")},
    ),
]
