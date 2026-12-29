"""Diagnostic (ground-truth) checkpoint: after release the bowl rests on the plate."""
import numpy as np
from gap.runtime.verify import Checkpoint


def _on(world) -> bool:
    return world.body("akita_black_bowl_1").is_on(world.body("plate_1"))


def _diag(world) -> dict:
    b = world.body("akita_black_bowl_1"); p = world.body("plate_1")
    q = np.asarray(b.quaternion_wxyz, float)
    tilt = float(np.degrees(2 * np.arccos(min(1.0, np.hypot(q[0], q[3])))))
    return {"bowl_pos": [round(float(v), 4) for v in b.position],
            "plate_pos": [round(float(v), 4) for v in p.position],
            "dxy": [round(float(v), 4) for v in (b.xy - p.xy)], "tilt_deg": round(tilt, 1),
            "bowl_contacts": sorted(b.contacts), "bowl_vel": [round(float(v), 3) for v in b.linear_velocity]}


CHECKPOINTS = [Checkpoint(name="bowl_on_plate", subgraph="transport_sg", predicate=_on,
                          rationale="Released bowl rests on the plate.",
                          validate=True, diagnostics_fn=_diag)]
