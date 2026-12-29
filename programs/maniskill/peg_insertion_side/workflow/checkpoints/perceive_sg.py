"""Evaluator-side checks for perceive_sg: perceived peg and hole against privileged poses (diagnostic only)."""
import numpy as np
from gap.runtime.verify import Checkpoint
from scipy.spatial.transform import Rotation


def _errs(world, outputs):
    o = outputs or {}
    peg, head, box, hole = (world.body(n) for n in ("peg", "peg_head", "box", "box_hole"))
    L = float(np.linalg.norm(np.asarray(head.position) - np.asarray(peg.position)))
    Rb = Rotation.from_quat(np.roll(np.asarray(hole.quaternion_wxyz, dtype=float), -1)).as_matrix()
    ent = np.asarray(hole.position) - Rb[:, 0] * L
    d = {}
    try:
        e = np.asarray(o["hole_entrance"]) - ent
        d["hole_entrance_err_mm"] = [round(float(v) * 1000, 2) for v in e]
        d["hole_axis_err_deg"] = float(np.degrees(np.arccos(np.clip(np.asarray(o["hole_axis"]) @ Rb[:, 0], -1, 1))))
        d["peg_center_err_mm"] = [round(float(v) * 1000, 2) for v in np.asarray(o["peg_center"]) - np.asarray(peg.position)]
        Rp = Rotation.from_quat(np.roll(np.asarray(peg.quaternion_wxyz, dtype=float), -1)).as_matrix()
        d["peg_axis_err_deg"] = float(np.degrees(np.arccos(np.clip(np.asarray(o["peg_axis"]) @ Rp[:, 0], -1, 1))))
        d["peg_L_err_mm"] = round((float(o["peg_half_length"]) - L) * 1000, 2)
    except Exception as exc:
        d["error"] = str(exc)
    return d


def _ok(world, outputs):
    d = _errs(world, outputs)
    if "error" in d:
        return False
    return (max(abs(v) for v in d["hole_entrance_err_mm"]) < 2.5 and d["hole_axis_err_deg"] < 2.0
            and d["peg_axis_err_deg"] < 5.0 and max(abs(v) for v in d["peg_center_err_mm"][:2]) < 5.0)


CHECKPOINTS = [
    Checkpoint(name="scene_localised", subgraph="perceive_sg", predicate=_ok, diagnostics_fn=_errs, validate=True,
               rationale="hole entrance within 2.5 mm and axis within 2 deg; peg centre within 5 mm and its head "
                         "direction within 5 deg of the privileged poses"),
]
