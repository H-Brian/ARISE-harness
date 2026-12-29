"""Re-localize the pudding from the wrist camera looking down at it from the hover pose:
the upward-facing depth surface 12-45 mm above the table nearest the coarse estimate.
Returns the grasp pose (centre of the top face, jaws across the short side)."""
import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

"""Shared camera geometry helpers (pure numpy; no simulator access)."""
import numpy as np
from scipy.ndimage import binary_opening, label, uniform_filter
from scipy.spatial.transform import Rotation


def cam_by_name(cameras, name):
    if isinstance(cameras, dict):
        cameras = list(cameras.values())
    for c in cameras:
        if c.get("name") == name:
            return c
    return None


def pose_rt(pose):
    r, p = pose["rotation"], pose["position"]
    R = Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix()
    return R, np.array([p["x"], p["y"], p["z"]], dtype=np.float64)


def world_points(cam):
    """Per-pixel world points (H,W,3) and validity mask from a calibrated RGB-D frame."""
    dep = np.asarray(cam["depth"], dtype=np.float64)
    K = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = dep.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(dep) & (dep > 0.02) & (dep < 3.0)
    z = np.where(valid, dep, 0.0)
    pc = np.stack([(us - K[0, 2]) * z / K[0, 0], (vs - K[1, 2]) * z / K[1, 1], z], axis=-1)
    R, t = pose_rt(cam["pose"])
    return pc @ R.T + t, valid


def up_normal_z(P):
    dx = np.gradient(P, axis=1)
    dy = np.gradient(P, axis=0)
    n = np.cross(dx, dy)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    return uniform_filter(np.abs(n[..., 2]), 3)


def flat_top_blobs(cam, surface_z=0.0, h_lo=0.012, h_hi=0.045, nz_min=0.9, min_px=15,
                   exclude_xy=None):
    """Connected blobs of upward-facing surface pixels that sit h_lo..h_hi above the table.

    exclude_xy: list of (cx, cy, half_x, half_y) world rectangles to ignore (e.g. the basket).
    """
    P, valid = world_points(cam)
    H = P[..., 2] - surface_z
    m = valid & (H > h_lo) & (H < h_hi) & (up_normal_z(P) > nz_min)
    if exclude_xy:
        for (cx, cy, hx, hy) in exclude_xy:
            m &= ~((np.abs(P[..., 0] - cx) < hx) & (np.abs(P[..., 1] - cy) < hy))
    m = binary_opening(m, iterations=1)
    lab, n = label(m)
    rgb = np.asarray(cam["rgb"])
    out = []
    for i in range(1, n + 1):
        s = lab == i
        if int(s.sum()) < min_px:
            continue
        pts = P[s]
        out.append({"n": int(s.sum()), "pts": pts, "mask": s,
                    "xy": pts[:, :2].mean(0), "top": float(np.median(pts[:, 2])),
                    "rgb": rgb[s].reshape(-1, 3).mean(0)})
    return out


def footprint(pts_xy):
    """PCA footprint: centre (mid of 2-98% extents), long axis unit vector, length, width."""
    c = pts_xy.mean(0)
    cov = np.cov((pts_xy - c).T)
    ev, evec = np.linalg.eigh(cov)
    major = evec[:, 1]
    minor = np.array([-major[1], major[0]])
    a = (pts_xy - c) @ major
    b = (pts_xy - c) @ minor
    a_lo, a_hi = np.percentile(a, [1, 99])
    b_lo, b_hi = np.percentile(b, [1, 99])
    centre = c + major * 0.5 * (a_lo + a_hi) + minor * 0.5 * (b_lo + b_hi)
    return centre, major, float(a_hi - a_lo), float(b_hi - b_lo)


def v3(a):
    return {"x": float(a[0]), "y": float(a[1]), "z": float(a[2])}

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
    grasp_pose: dict
    pre_grasp_pose: dict
    target_obb: dict
    length_m: float
    width_m: float
    top_z: float
    evidence: str


def run(ctx: NodeContext, cameras: Any, arms: Any, coarse_xy: dict, theta: float,
        grip_below_top: float = 0.014, min_tcp_z: float = 0.010, hover_z: float = 0.22) -> Output:
    # Commanded poses are hand-frame poses; the pinch point sits tcp_offset below the hand.
    tcp = abs(float(ctx.tool("robot.describe_arm")["tcp_offset"]["z"]))
    wrist = cam_by_name(cameras, "robot0_eye_in_hand")
    cxy = np.array([coarse_xy["x"], coarse_xy["y"]])
    blobs = [b for b in flat_top_blobs(wrist) if np.linalg.norm(b["xy"] - cxy) < 0.07]
    src = "wrist"
    if not blobs:
        raise RuntimeError(f"NOT_FOUND: no flat-topped blob within 7 cm of coarse ({cxy[0]:.3f},{cxy[1]:.3f}) in the wrist view")
    best = max(blobs, key=lambda b: b["n"])
    pts = best["pts"]
    centre, major, length, width = footprint(pts[:, :2])
    top = float(np.median(pts[:, 2]))
    axis_deg = float(np.degrees(np.arctan2(major[1], major[0])))
    th = grasp_theta(axis_deg, theta, 0)
    rot = topdown_quat(th)
    z = max(min_tcp_z, top - grip_below_top) + tcp
    grasp = {"position": {"x": float(centre[0]), "y": float(centre[1]), "z": float(z)}, "rotation": rot}
    pre = {"position": {"x": float(centre[0]), "y": float(centre[1]), "z": float(hover_z)}, "rotation": rot}
    q = topdown_quat(np.radians(axis_deg) + np.pi / 2)
    obb = {"center": v3([centre[0], centre[1], top / 2]), "extent": v3([length / 2, width / 2, top / 2]),
           "orientation": {"w": float(np.cos(np.radians(axis_deg) / 2)), "x": 0.0, "y": 0.0,
                           "z": float(np.sin(np.radians(axis_deg) / 2))}}
    ev = (f"{src}: c=({centre[0]:.3f},{centre[1]:.3f}) {length*1000:.0f}x{width*1000:.0f}mm top={top:.3f} "
          f"axis={axis_deg:.0f}deg n={best['n']} hand_z={z:.3f} theta={np.degrees(th):.0f}deg ({len(blobs)} blobs near)")
    log.info("refine", extra={"data": {"evidence": ev}})
    return {"grasp_pose": grasp, "pre_grasp_pose": pre, "target_obb": obb, "length_m": length,
            "width_m": width, "top_z": top, "evidence": ev}
