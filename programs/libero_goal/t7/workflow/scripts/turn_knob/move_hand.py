"""Move the hand to a top-down pose relative to the perceived knob.

Position: fingertip point at (knob.x + dx, knob.y + dy) and tip_height_m above
the fitted table (the flange sits tip_drop_m above the fingertips).
Orientation: top-down, turned grasp_yaw_deg + yaw_deg about +z from the
robot's home hand orientation (at yaw 0 the jaws close across a fin running
along robot x). grasp_yaw_deg comes from plan_grasp; yaw_deg is the twist
applied on top of it (positive = CCW, the knob's turn-on direction).
"""
from typing import Any, TypedDict
import logging
import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)
R_HOME = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])


class Output(TypedDict):
    route: str
    target: dict
    reached: dict
    error_m: float
    yaw_err_deg: float


def run(ctx: NodeContext, knob_center: Any = None, table_z: float = 0.0, dx: float = 0.0, dy: float = 0.0,
        tip_height_m: float = 0.10, yaw_deg: float = 0.0, grasp_yaw_deg: float = 0.0, tip_drop_m: float = 0.105,
        cartesian: bool = False, tolerate_stall: bool = False) -> Output:
    r = Rotation.from_euler("z", float(grasp_yaw_deg) + yaw_deg, degrees=True).as_matrix() @ R_HOME
    q = Rotation.from_matrix(r).as_quat()
    tgt = {"position": {"x": float(knob_center["x"]) + dx, "y": float(knob_center["y"]) + dy,
                        "z": float(table_z) + tip_height_m + tip_drop_m},
           "rotation": {"x": float(q[0]), "y": float(q[1]), "z": float(q[2]), "w": float(q[3])}}
    try:
        if cartesian:
            ctx.tool("robot.go_to_pose_cartesian", pose=tgt)
        else:
            ctx.tool("robot.go_to_pose", pose=tgt)
    except Exception as e:
        if not tolerate_stall:
            raise
        log.info("stall", extra={"data": {"err": str(e)[:300]}})
    got = ctx.tool("robot.get_ee_pose")["pose"]
    p = got["position"]
    err = float(sum((p[a] - tgt["position"][a]) ** 2 for a in "xyz") ** 0.5)
    rg = Rotation.from_quat([got["rotation"][a] for a in "xyzw"]).as_matrix()
    yerr = float(np.degrees(np.arccos(np.clip((np.trace(r.T @ rg) - 1) / 2, -1, 1))))
    log.info("move", extra={"data": {"target": tgt["position"], "reached": p, "err": err, "rot_err_deg": yerr}})
    return {"route": "ok", "target": tgt["position"], "reached": p, "error_m": err, "yaw_err_deg": yerr}
