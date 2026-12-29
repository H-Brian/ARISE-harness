"""Pick the hand yaw that closes the jaws across the knob's fin.

The fin heading is an axis (mod 180 deg); at hand yaw 0 the jaws close across
a fin running along robot x, so every fin_yaw + k*180 is a valid grasp yaw.
Keep those that leave room for the CCW twist inside the wrist's travel
(joint7 = home - yaw) and take the one nearest the hand's current yaw, so the
wrist does not swing half a turn before it descends.
"""
from typing import TypedDict
import logging
import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)
R_HOME = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])


class Output(TypedDict):
    route: str
    grasp_yaw_deg: float
    hand_yaw_deg: float


def run(ctx: NodeContext, fin_yaw_deg: float = 0.0, twist_deg: float = 80.0,
        min_yaw_deg: float = -115.0, max_yaw_deg: float = 200.0) -> Output:
    rot = ctx.tool("robot.get_ee_pose")["pose"]["rotation"]
    rz = Rotation.from_quat([rot[a] for a in "xyzw"]).as_matrix() @ R_HOME.T
    hand = float(np.degrees(np.arctan2(rz[1, 0], rz[0, 0])))
    cands = [float(fin_yaw_deg) + 180.0 * k for k in range(-3, 4)]
    ok = [c for c in cands if min_yaw_deg <= c and c + twist_deg <= max_yaw_deg]
    best = min(ok, key=lambda c: abs(c - hand))
    log.info("grasp_yaw", extra={"data": {"fin": fin_yaw_deg, "hand": hand, "grasp": best}})
    return {"route": "ok", "grasp_yaw_deg": best, "hand_yaw_deg": hand}
