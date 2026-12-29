"""Move the open hand above the coarse pudding position, already turned to the
grasp yaw, high enough that the wrist camera sees the whole box."""
import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext

def topdown_quat(theta):
    """Top-down hand rotation Rz(theta) @ diag(1,-1,-1) as a wxyz dict.
    Measured on this hand: the jaws close along the hand's local x, i.e. along
    (cos theta, sin theta, 0) in world (at the start pose theta=-90 deg they close along y)."""
    from scipy.spatial.transform import Rotation as _R
    import numpy as _np
    m = _R.from_euler("z", theta).as_matrix() @ _np.diag([1.0, -1.0, -1.0])
    x, y, z, w = _R.from_matrix(m).as_quat()
    return {"w": float(w), "x": float(x), "y": float(y), "z": float(z)}


def current_theta(rot):
    """Yaw theta of the current (approximately top-down) hand rotation in the same family."""
    from scipy.spatial.transform import Rotation as _R
    import numpy as _np
    m = _R.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]]).as_matrix() @ _np.diag([1.0, -1.0, -1.0])
    return float(_np.arctan2(m[1, 0], m[0, 0]))


def grasp_theta(long_axis_deg, theta_now, prefer=0):
    """Hand yaw that closes the jaws across the object's short axis, nearest theta_now.
    The closing axis (cos t, sin t) must be perpendicular to the long axis (cos a, sin a):
    t = a + pi/2 (mod pi)."""
    import numpy as _np
    a = _np.radians(long_axis_deg) + _np.pi / 2
    cands = [a + k * _np.pi for k in range(-3, 4)]
    def wrap(d):
        return (d + _np.pi) % (2 * _np.pi) - _np.pi
    cands.sort(key=lambda t: (abs(wrap(t - theta_now)), prefer * wrap(t - theta_now)))
    t = cands[0]
    return float(theta_now + wrap(t - theta_now))


log = logging.getLogger(__name__)


class Output(TypedDict):
    theta: float
    hover_z: float


def run(ctx: NodeContext, target_xy: dict, long_axis_deg: float, hover_z: float = 0.22,
        yaw_ref_deg: float = -90.0) -> Output:
    # Of the two equivalent jaw yaws (180 deg apart) take the one nearest yaw_ref (the start
    # posture's yaw, where joint7 sits mid-travel): the base turns toward the basket during the
    # carry and the wrist must keep travel on joint7 for that turn.
    ee = ctx.tool("robot.get_ee_pose")["pose"]
    th0 = current_theta(ee["rotation"])
    th = grasp_theta(long_axis_deg, float(np.radians(yaw_ref_deg)), 0)
    pose = {"position": {"x": float(target_xy["x"]), "y": float(target_xy["y"]), "z": float(hover_z)},
            "rotation": topdown_quat(th)}
    ctx.tool("robot.go_to_pose_cartesian", pose=pose)
    log.info("hover", extra={"data": {"theta0_deg": th0 * 57.2958, "theta_deg": th * 57.2958}})
    return {"theta": th, "hover_z": float(hover_z)}
