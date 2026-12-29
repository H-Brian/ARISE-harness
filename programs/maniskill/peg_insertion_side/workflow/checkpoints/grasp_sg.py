"""Evaluator-side checks for grasp_sg (privileged state; diagnostic only, never read by the graph)."""
import numpy as np
from gap.runtime.verify import Checkpoint
from scipy.spatial.transform import Rotation


def _lifted(world) -> bool:
    return float(world.body("peg").position[2]) > 0.05


def _diag(world, outputs=None):
    peg, head = world.body("peg"), world.body("peg_head")
    r = world.robot()
    R = Rotation.from_quat(np.roll(np.asarray(r.ee_quaternion_wxyz, dtype=float), -1)).as_matrix()
    h_in_tcp = R.T @ (np.asarray(head.position) - np.asarray(r.ee_position))
    Rp = Rotation.from_quat(np.roll(np.asarray(peg.quaternion_wxyz, dtype=float), -1)).as_matrix()
    ax_in_tcp = R.T @ Rp[:, 0]
    return {"peg_z": float(peg.position[2]), "head_in_tcp_true": [round(float(v), 4) for v in h_in_tcp],
            "axis_in_tcp_true": [round(float(v), 4) for v in ax_in_tcp],
            "head_in_tcp_model": (outputs or {}).get("head_in_tcp")}


def _measured_ok(world, outputs=None) -> bool:
    d = _diag(world, outputs)
    m = (outputs or {}).get("head_in_tcp")
    if not m:
        return False
    t = d["head_in_tcp_true"]
    return abs(m[0] - t[0]) < 0.003 and abs(m[2] - t[2]) < 0.003


CHECKPOINTS = [
    Checkpoint(name="peg_lifted", subgraph="grasp_sg", predicate=_lifted, diagnostics_fn=_diag, validate=True,
               rationale="after the lift the peg's centre is above 5 cm (it is held, not left on the table)"),
    Checkpoint(name="in_hand_measured", subgraph="grasp_sg", predicate=_measured_ok, diagnostics_fn=_diag,
               validate=True, rationale="the camera-measured head position in the TCP frame is within 3 mm "
                                        "(across and vertical) of the true one"),
]
