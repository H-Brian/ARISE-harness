"""Grasp a horizontal drawer handle bar from the front.

The bar runs along the face (face_right) and stands proud of it; the hand approaches along the face's inward
normal with the jaws closing vertically (one finger above the bar, one below), so the fingers never need to
fit in the gap behind the bar and the drawers above/below stay clear. Three straight servo legs: a hover in
front of and above the handle (the 90 deg wrist turn happens here, away from the cabinet), a drop to handle
height, then straight in along the normal until the grip point sits on the bar centre; then close.
Targets are the hand pose; the grip point lies tcp_len ahead of it along the approach axis.
"""
from typing import Any, TypedDict
import logging
import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    rotation: dict[str, float]
    grip_target: dict[str, float]
    achieved: dict[str, float]
    gripper_fraction: float
    evidence: str


def _vec(v: Any) -> np.ndarray:
    if isinstance(v, dict):
        return np.array([v["x"], v["y"], v["z"]], dtype=np.float64)
    return np.asarray(v, dtype=np.float64).reshape(3)


def _v3(a) -> dict[str, float]:
    return {"x": float(a[0]), "y": float(a[1]), "z": float(a[2])}


def front_grasp_frame(normal: np.ndarray, pitch_deg: float = 0.0, roll_sign: float = 1.0):
    """Hand rotation and approach axis for grasping a horizontal bar on a face with outward ``normal``.

    The approach points into the face, pitched ``pitch_deg`` downward; the jaws close perpendicular to the bar
    (in the vertical plane through the normal). Measured on this hand: the jaws close along its local x.
    """
    n = normal.copy()
    n[2] = 0.0
    n /= np.linalg.norm(n)
    up = np.array([0.0, 0.0, 1.0])
    t = np.radians(pitch_deg)
    z_ax = -np.cos(t) * n - np.sin(t) * up          # approach: into the face, tilted down
    bar = np.cross(-n, up)                          # the bar runs along the face, horizontally
    x_ax = np.cross(bar, z_ax)
    x_ax /= np.linalg.norm(x_ax)
    if x_ax[2] < 0:
        x_ax = -x_ax
    x_ax = x_ax * roll_sign
    y_ax = np.cross(z_ax, x_ax)
    q = Rotation.from_matrix(np.stack([x_ax, y_ax, z_ax], axis=1)).as_quat()
    return {"x": float(q[0]), "y": float(q[1]), "z": float(q[2]), "w": float(q[3])}, z_ax


def _ee(ctx) -> np.ndarray:
    p = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    return _vec(p)


def run(ctx: NodeContext, handle: Any, face_normal: Any, tcp_len: float = 0.107, standoff: float = 0.10,
        hover_z: float = 0.25, insert: float = 0.0, grip_settle: int = 12,
        close: bool = True, roll_sign: float = 1.0,
        pitch_deg: float = 20.0, open_fraction: float = 0.6) -> Output:
    h = _vec(handle)
    n = _vec(face_normal)
    n[2] = 0.0
    n /= np.linalg.norm(n)
    # Pitching the approach down lifts the hand's housing (it trails the grip point up and back), so it clears
    # the plate that can sit on the table right below the handle; the jaws open only part way so the upper
    # finger, which the pitch moves toward the face, stays off the drawer front.
    rot, a = front_grasp_frame(n, pitch_deg, roll_sign)

    def hand_for(grip: np.ndarray) -> dict:
        p = grip - tcp_len * a
        return {"position": _v3(p), "rotation": rot}

    ctx.tool("robot.set_grip", fraction=float(open_fraction), settle_steps=0)
    pre = h - standoff * a
    # The wrist turn (top-down -> facing the cabinet) swings the hand's housing low; do it with the hand at
    # hover_z, above everything on the table, then drop straight down in front of the handle.
    hover = pre.copy()
    hover[2] = max(float(hover_z), float(pre[2]))
    ctx.tool("robot.go_to_pose_cartesian", pose=hand_for(hover))
    ctx.tool("robot.go_to_pose_cartesian", pose=hand_for(pre))
    grip = h - insert * n
    stall = ""
    try:
        ctx.tool("robot.go_to_pose_cartesian", pose=hand_for(grip))
    except Exception as exc:  # fingertips reach the drawer face before the grip point reaches the bar centre
        stall = str(exc)[:200]
    if close:
        ctx.tool("robot.close_gripper", settle_steps=int(grip_settle))
    frac = float(ctx.tool("robot.get_gripper")["position"])
    ee = _ee(ctx)
    ev = f"grip target {np.round(grip, 3).tolist()}, hand at {np.round(ee, 3).tolist()}, jaw fraction {frac:.3f}; approach stall: {stall}"
    log.info("grasp", extra={"data": {"frac": frac, "hand": ee.tolist()}})
    return {"route": "grasped", "rotation": rot, "grip_target": _v3(grip), "achieved": _v3(ee),
            "gripper_fraction": frac, "evidence": ev}
