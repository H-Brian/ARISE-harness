"""Look again up close: re-find the cap with the wrist camera at the stand-off.

The head camera sees bottles near the right edge of its view only in part
(x > ~0.22 m at y < -0.05 m), and the cap's centre then comes out up to 1.5 cm
short in x -- enough for a descending finger to land on the bottle's shoulder.
At the stand-off the moving arm's own wrist camera looks down past the open
fingers at the cap from ~15 cm. Its depth pixels within ``radius_m`` of the
expected axis and below the fingertips are lifted into the world; a circle is
fitted through the true rim of the cap's top face (top 5 mm) -- the outline
pixels not cut by the image border or an occluder, so a cap only partly in view
still gives an unbiased centre -- and the grasp is re-centred on it when it
agrees with the head camera to within ``max_shift_m`` (picking-objects-by-axis'
stand-off look with an agreement check). The grasp keeps its rotation and
height offset below the top; the hand is still at the stand-off, so the
approach stays a straight move along the approach axis.
"""

import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext
from scipy.ndimage import binary_erosion, maximum_filter, minimum_filter
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)

TCP_OFFSET = 0.12
CAMERA = {0: "left_camera", 1: "right_camera"}


class Output(TypedDict):
    grasp_pose: dict
    grasp_tcp: dict
    bottle_axis: dict
    shift_m: float
    refined: bool


def _world(cam: dict) -> tuple[np.ndarray, np.ndarray]:
    depth = np.asarray(cam["depth"], dtype=np.float64)
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0)
    z = np.where(valid, depth, 0.0)
    pc = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], axis=-1)
    if cam.get("pose_mat") is not None:
        m = np.asarray(cam["pose_mat"], dtype=np.float64)
    else:
        p, r = cam["pose"]["position"], cam["pose"]["rotation"]
        m = np.eye(4)
        m[:3, :3] = Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix()
        m[:3, 3] = [p["x"], p["y"], p["z"]]
    return pc @ m[:3, :3].T + m[:3, 3], valid


def rim_circle(world: np.ndarray, valid: np.ndarray, face: np.ndarray, top: float,
               border_px: int = 3) -> tuple[float, float, float, int] | None:
    """Circle through the cap face's true rim: its outline pixels whose neighbourhood drops away below the
    face and holds nothing above it -- outline pixels cut by the image border or by an occluder are left out,
    so a cap seen only in part still gives an unbiased centre."""
    h, w = face.shape
    z = np.where(valid, world[..., 2], np.nan)
    outline = face & ~binary_erosion(face)
    inner = np.zeros_like(face)
    inner[border_px:h - border_px, border_px:w - border_px] = True
    z_lo = np.where(np.isnan(z), np.inf, z)
    z_hi = np.where(np.isnan(z), -np.inf, z)
    drops = minimum_filter(z_lo, size=5) < top - 0.01
    clear = maximum_filter(z_hi, size=5) < top + 0.01
    rim = outline & inner & drops & clear
    pts = world[rim][:, :2]
    if len(pts) < 12:
        return None
    a = np.c_[2.0 * pts, np.ones(len(pts))]
    sol = np.linalg.lstsq(a, (pts ** 2).sum(axis=1), rcond=None)[0]
    for _ in range(3):   # trim outline pixels far off the circle (a label edge, a stray pixel)
        rad = np.sqrt(max(sol[2] + sol[:2] @ sol[:2], 0.0))
        res = np.abs(np.hypot(pts[:, 0] - sol[0], pts[:, 1] - sol[1]) - rad)
        keep = res < max(0.002, 2.5 * np.median(res))
        if keep.sum() < 12:
            break
        pts = pts[keep]
        a = np.c_[2.0 * pts, np.ones(len(pts))]
        sol = np.linalg.lstsq(a, (pts ** 2).sum(axis=1), rcond=None)[0]
    rad = float(np.sqrt(max(sol[2] + sol[:2] @ sol[:2], 0.0)))
    return float(sol[0]), float(sol[1]), rad, len(pts)


def run(ctx: NodeContext, arm_id: int, bottle_obb: dict, grasp_pose: dict, grasp_tcp: dict,
        radius_m: float = 0.06, max_shift_m: float = 0.02, min_points: int = 30, min_rim_px: int = 40,
        min_cap_radius_m: float = 0.015) -> Output:
    c = bottle_obb["center"]
    table = float(c["z"]) - float(bottle_obb["extent"]["z"])
    top_head = float(c["z"]) + float(bottle_obb["extent"]["z"])
    keep = {"grasp_pose": grasp_pose, "grasp_tcp": grasp_tcp,
            "bottle_axis": {"x": float(c["x"]), "y": float(c["y"]), "z": table}, "shift_m": 0.0, "refined": False}
    obs = ctx.tool("robot.get_observation")
    cams = obs["cameras"] if isinstance(obs["cameras"], list) else list(obs["cameras"].values())
    cam = next((cc for cc in cams if cc.get("name") == CAMERA[int(arm_id)]), None)
    if cam is None:
        logger.info("no wrist camera frame; keeping the head-camera grasp")
        return keep
    tcp_now = ctx.tool("robot.get_tcp_pose", arm_id=int(arm_id))["pose"]["position"]
    world, valid = _world(cam)
    near = np.hypot(world[..., 0] - c["x"], world[..., 1] - c["y"]) < radius_m
    z = world[..., 2]
    sel = valid & near & (z > table + 0.02) & (z < min(top_head + 0.03, float(tcp_now["z"]) - 0.02))
    pts = world[sel]
    if len(pts) < min_points:
        logger.info(f"wrist look: only {len(pts)} bottle points; keeping the head-camera grasp")
        return keep
    top = float(np.percentile(pts[:, 2], 98))
    face = sel & (z > top - 0.005)
    n_face = int(face.sum())
    if n_face < min_points:
        logger.info(f"wrist look: only {n_face} cap px; keeping the head-camera grasp")
        return keep
    fit = rim_circle(world, valid, face, top)
    if fit is None or fit[3] < min_rim_px or not min_cap_radius_m < fit[2] < 0.045:
        logger.info(f"wrist look: no usable cap rim ({fit}); keeping the head-camera grasp")
        return keep
    cx, cy, rad, n_rim = fit
    shift = float(np.hypot(cx - c["x"], cy - c["y"]))
    if shift > max_shift_m:
        logger.info(f"wrist look: cap at ({cx:.3f},{cy:.3f}) is {shift * 100:.1f} cm from the head camera's; "
                    f"keeping the head-camera grasp")
        return keep
    dz_top = top - top_head
    t = np.array([cx, cy, float(grasp_tcp["z"]) + dz_top])
    q = grasp_pose["rotation"]
    d = Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).apply([1.0, 0.0, 0.0])
    ee = t - TCP_OFFSET * d
    logger.info(f"wrist look: cap ({cx:.4f},{cy:.4f}) r={rad * 100:.1f}cm top {top:.3f} ({dz_top * 1000:+.0f} mm), "
                f"shift {shift * 1000:.0f} mm from head camera, {n_rim} rim px of {n_face} cap px")
    return {"grasp_pose": {"position": {"x": float(ee[0]), "y": float(ee[1]), "z": float(ee[2])}, "rotation": q},
            "grasp_tcp": {"x": float(t[0]), "y": float(t[1]), "z": float(t[2])},
            "bottle_axis": {"x": cx, "y": cy, "z": table}, "shift_m": shift, "refined": True}
