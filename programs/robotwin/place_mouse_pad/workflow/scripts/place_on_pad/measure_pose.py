"""Where to show the held mouse to the front camera.

The mouse is turned so its long axis runs along world x (jaws closing along
world y, psi +-90, the one nearer the grasp's psi first) and held near the
middle of the table in front of the front camera, low enough that the camera
sees it from the side under the hand: both of its ends are then in view and
the hand covers only its middle. The first candidate the planner can reach
from where the arm is now is used.
"""

import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)
TCP_OFFSET = 0.12


class Output(TypedDict):
    psi_measure: float
    measure_pose: dict
    evidence: str


def _pose(x: float, y: float, z: float, psi_deg: float) -> dict:
    p = np.radians(psi_deg)
    xa = np.array([0.0, 0.0, -1.0])
    ya = np.array([np.cos(p), np.sin(p), 0.0])
    q = Rotation.from_matrix(np.column_stack([xa, ya, np.cross(xa, ya)])).as_quat()
    return {"position": {"x": float(x), "y": float(y), "z": float(z)},
            "rotation": {"w": float(q[3]), "x": float(q[0]), "y": float(q[1]), "z": float(q[2])}}


def run(
    ctx: NodeContext,
    arm_id: int = 1,
    psi_deg: float = 0.0,
    tcp_dz: float = 0.04,
    table_z: float = 0.74,
    spots: list = ((0.06, -0.05), (0.09, -0.05), (0.06, -0.09), (0.03, -0.03)),
    lift_dz: float = 0.10,
) -> Output:
    side = 1.0 if arm_id == 1 else -1.0
    first = 90.0 if psi_deg >= 0 else -90.0
    z = table_z + tcp_dz + lift_dz + TCP_OFFSET
    tried = []
    for psi_m in (first, -first):
        for sx, sy in spots:
            pose = _pose(side * sx, sy, z, psi_m)
            try:
                ok = bool(ctx.tool("robot.plan_to_pose", arm_id=arm_id, pose=pose).get("reachable"))
            except Exception as e:  # noqa: BLE001
                ok = False
                tried.append(f"{psi_m:+.0f}@({side * sx:.2f},{sy:.2f}): {str(e)[:80]}")
                continue
            if ok:
                return {"psi_measure": psi_m, "measure_pose": pose,
                        "evidence": f"show pose psi {psi_m:+.0f} at ({side * sx:.2f}, {sy:.2f}) after {len(tried)} refusals"}
            tried.append(f"{psi_m:+.0f}@({side * sx:.2f},{sy:.2f}): unreachable")
    raise RuntimeError("no reachable pose to show the held mouse to the front camera: " + "; ".join(tried))
