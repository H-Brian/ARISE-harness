"""Plan one corrective inside-rim nudge of the plate along its measured error.

Same contact as leg B of plan_drag: fingertips lowered at the plate centre 2 mm
above its floor, jaws opened part way with the closing axis perpendicular to
the error so two fingertips cradle the inner rim, then short sub-steps (a
saturated move hops the 20-deg rim). The plate trails the fingertip pair by LAG.
"""
from typing import Any, TypedDict
import logging
import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)

EE_TO_TIP = 0.1143
FLOOR_H = 0.0068


class Output(TypedDict):
    route: str
    hover: dict
    down: dict
    steps: list
    up: dict


def _pose(p, z, rot):
    return {"position": {"x": float(p[0]), "y": float(p[1]), "z": float(z)}, "rotation": dict(rot)}


def _yawed(rot: dict, d) -> dict:
    r0 = Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]])
    c = r0.apply([0.0, 1.0, 0.0])
    want = np.array([-d[1], d[0]])
    a = float(np.arctan2(c[0] * want[1] - c[1] * want[0], c[0] * want[0] + c[1] * want[1]))
    if a > np.pi / 2:
        a -= np.pi
    elif a < -np.pi / 2:
        a += np.pi
    q = (Rotation.from_euler("z", a) * r0).as_quat()
    return {"x": float(q[0]), "y": float(q[1]), "z": float(q[2]), "w": float(q[3])}


def run(ctx: NodeContext, home_rotation: Any = None, plate_center: Any = None, target_xy: Any = None,
        table_z: float = -0.012, lag_m: float = 0.041, tip_above_floor_m: float = 0.002,
        hover_h_m: float = 0.05, substeps: int = 4) -> Output:
    p = np.array(plate_center, dtype=float)
    t = np.array(target_xy, dtype=float)
    e = t - p
    n = float(np.linalg.norm(e))
    d = e / n if n > 1e-6 else np.array([-1.0, 0.0])
    rot = _yawed(home_rotation, d)
    z = lambda h: table_z + h + EE_TO_TIP
    dz = z(FLOOR_H + tip_above_floor_m)
    end = t + lag_m * d
    k = max(1, int(substeps))
    steps = [_pose(p + (end - p) * (i + 1) / k, dz, rot) for i in range(k)]
    log.info("nudge_plan", extra={"data": {"plate": p.tolist(), "target": t.tolist(), "err_m": n}})
    return {"route": "planned", "hover": _pose(p, z(hover_h_m), rot), "down": _pose(p, dz, rot),
            "steps": steps, "up": _pose(end, z(hover_h_m), rot)}
