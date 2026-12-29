"""Short-axis top-down grasp for the mouse, from its perceived footprint.

The aloha-agilex end pose's +x points out through the fingers and the jaws
close along its +y. A top-down grasp therefore has x = world down and
y = (cos psi, sin psi, 0); psi is set across the mouse's measured long axis so
the jaws close over its width. The arm is the one on the mouse's side.
psi is kept in [-90, 90] (the other choice, psi + 180, closes the same way);
the planner is asked first and the flipped wrist is tried if it refuses.
The fingertips reach fingertip_below_tcp_m below the gripper centre (measured:
a deeper target only presses them into the table), so the gripper centre
goes to that depth plus a small clearance above the table: the jaws then
close over the mouse from just above its underside.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)
TCP_OFFSET = 0.12   # gripper centre along the end pose's +x


class Output(TypedDict):
    arm_id: int
    psi_deg: float
    hover_pose: dict
    grasp_pose: dict
    lift_pose: dict
    tcp_dz: float
    mouse_center: dict
    evidence: str


def top_down_quat(psi_deg: float) -> dict:
    p = np.radians(psi_deg)
    x = np.array([0.0, 0.0, -1.0])
    y = np.array([np.cos(p), np.sin(p), 0.0])
    z = np.cross(x, y)
    q = Rotation.from_matrix(np.column_stack([x, y, z])).as_quat()
    return {"w": float(q[3]), "x": float(q[0]), "y": float(q[1]), "z": float(q[2])}


def ee_pose(tcp_xyz, psi_deg: float) -> dict:
    return {"position": {"x": float(tcp_xyz[0]), "y": float(tcp_xyz[1]), "z": float(tcp_xyz[2] + TCP_OFFSET)},
            "rotation": top_down_quat(psi_deg)}


def _wrap90(a: float) -> float:
    a = (a + 180.0) % 360.0 - 180.0
    if a > 90.0:
        a -= 180.0
    elif a <= -90.0:
        a += 180.0
    return a


def run(
    ctx: NodeContext,
    mouse_obb: Any = None,
    yaw_deg: float = 0.0,
    height_m: float = 0.04,
    table_z: float = 0.74,
    fingertip_below_tcp_m: float = 0.036,
    finger_clearance_m: float = 0.004,
    hover_dz: float = 0.10,
    lift_dz: float = 0.10,
) -> Output:
    c = mouse_obb["center"]
    cx, cy = float(c["x"]), float(c["y"])
    arm = 1 if cx > 0 else 0
    tcp_dz = fingertip_below_tcp_m + finger_clearance_m
    psi0 = _wrap90(float(yaw_deg) + 90.0)
    tried = []
    chosen = None
    for psi in (psi0, psi0 + 180.0 if psi0 <= 0 else psi0 - 180.0):
        hover = ee_pose((cx, cy, table_z + tcp_dz + hover_dz), psi)
        try:
            r = ctx.tool("robot.plan_to_pose", arm_id=arm, pose=hover)
            ok = bool(r.get("reachable"))
        except Exception as e:  # noqa: BLE001
            r, ok = {"error": str(e)}, False
        tried.append({"psi": psi, "plan": r})
        if ok:
            chosen = psi
            break
    if chosen is None:
        raise RuntimeError(f"no reachable top-down hover over the mouse at ({cx:.3f}, {cy:.3f}): {tried}")
    hover = ee_pose((cx, cy, table_z + tcp_dz + hover_dz), chosen)
    grasp = ee_pose((cx, cy, table_z + tcp_dz), chosen)
    lift = ee_pose((cx, cy, table_z + tcp_dz + lift_dz), chosen)
    ev = (f"arm {arm}, mouse ({cx:.4f}, {cy:.4f}) long axis {yaw_deg:.1f} deg, height {1000 * height_m:.0f} mm; "
          f"jaws at psi {chosen:.1f} deg, tcp {1000 * tcp_dz:.0f} mm above table")
    logger.info("grasp", extra={"data": {"arm": arm, "psi": chosen, "tcp_dz": tcp_dz, "tried": tried}})
    return {"arm_id": arm, "psi_deg": float(chosen), "hover_pose": hover, "grasp_pose": grasp, "lift_pose": lift, "tcp_dz": float(tcp_dz),
            "mouse_center": {"x": cx, "y": cy, "z": table_z}, "evidence": ev}
