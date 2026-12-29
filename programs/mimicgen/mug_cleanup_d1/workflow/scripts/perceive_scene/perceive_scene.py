"""Localize the drawer cabinet (top face, yaw, handle bar) and the mug from the fixed RGB-D cameras.

Promptless depth + colour segmentation in the spirit of perceiving-objects-by-height:
every valid pixel of the agentview and frontview cameras is back-projected into the
robot-base frame, the table plane is the dominant low height, and objects are the pixels
standing above it.

- drawer top face: red pixels ~0.13 m above the table; a min-area rectangle gives its yaw
  (the cabinet top is square, the front can only face -y within +-45 deg, so yaw mod 90
  is unambiguous); the front direction f = (sin yaw, -cos yaw).
- handle bar: tan pixels 0.09-0.14 m above the table; the bar is the slice of them
  farthest along f.
- mug: non-red pixels 5-90 mm above the table away from the cabinet; a circle fit to the
  rim gives its axis, pixels outside the rim radius give the handle direction.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.ndimage import label
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    table_z: float
    drawer: dict
    mug: dict
    cloud_summary: dict


def _pose_mat(pose):
    r, p = pose["rotation"], pose["position"]
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix()
    m[:3, 3] = [p["x"], p["y"], p["z"]]
    return m


def _points(cam):
    dep = np.asarray(cam["depth"], dtype=np.float64)
    if dep.ndim == 3:
        dep = dep[..., 0]
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = dep.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(dep) & (dep > 0.05) & (dep < 5.0)
    z = np.where(valid, dep, 0.0)
    c = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], axis=-1)
    m = _pose_mat(cam["pose"])
    return c @ m[:3, :3].T + m[:3, 3], valid


def _circle_fit(xy):
    a = np.column_stack([2 * xy[:, 0], 2 * xy[:, 1], np.ones(len(xy))])
    b = (xy ** 2).sum(1)
    sol, *_ = np.linalg.lstsq(a, b, rcond=None)
    cx, cy = sol[0], sol[1]
    r = np.sqrt(max(sol[2] + cx * cx + cy * cy, 0.0))
    return np.array([cx, cy]), float(r)


def _robust_circle(xy, r_expect=0.032, iters=4):
    c, r = _circle_fit(xy)
    for _ in range(iters):
        d = np.abs(np.linalg.norm(xy - c, axis=1) - r)
        keep = d < max(0.004, 2.5 * np.median(d))
        if keep.sum() < 10:
            break
        c, r = _circle_fit(xy[keep])
    return c, r


def run(ctx: NodeContext, cameras: Any = None) -> Output:
    obs = ctx.tool("robot.get_observation")
    cams = obs["cameras"]
    if isinstance(cams, dict):
        cams = list(cams.values())
    use = cameras or ["agentview", "frontview"]
    P_all, C_all, cam_xy = [], [], []
    for cam in cams:
        if cam.get("name") not in use:
            continue
        P, valid = _points(cam)
        cam_xy.append([cam["pose"]["position"]["x"], cam["pose"]["position"]["y"]])
        rgb = np.asarray(cam["rgb"]).astype(np.int32)
        P_all.append(P[valid])
        C_all.append(rgb[valid])
    if not P_all:
        raise RuntimeError("perceive_scene: no agentview/frontview camera in observation")
    P = np.concatenate(P_all)
    C = np.concatenate(C_all)
    r, g, b = C[:, 0], C[:, 1], C[:, 2]

    # table plane height: dominant height in the table region
    region = (P[:, 0] > 0.2) & (P[:, 0] < 0.95) & (np.abs(P[:, 1]) < 0.45) & (P[:, 2] > -0.3) & (P[:, 2] < 0.1)
    hz = P[region, 2]
    hist, edges = np.histogram(hz, bins=np.arange(-0.3, 0.1, 0.002))
    i = int(np.argmax(hist))
    table_z = float(np.median(hz[(hz >= edges[i] - 0.004) & (hz <= edges[i + 1] + 0.004)]))
    H = P[:, 2] - table_z

    red = (r > g + 50) & (r > b + 50)
    tan = (r - b > 40) & (g - b > 15) & (r - g < 70) & (r - g > 15)

    # ---- drawer top face
    top = red & (H > 0.11) & (H < 0.16) & region
    T = P[top]
    if len(T) < 200:
        raise RuntimeError(f"perceive_scene: drawer top face not found ({len(T)} red px 0.11-0.16 m above table)")
    top_z = float(np.median(T[:, 2]))
    T = T[np.abs(T[:, 2] - top_z) < 0.008]
    xy = T[:, :2]
    c0 = xy.mean(0)
    best = None
    for a in np.radians(np.arange(-45.0, 45.0, 0.25)):
        rm = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        q = (xy - c0) @ rm
        lo, hi = np.percentile(q, 1, axis=0), np.percentile(q, 99, axis=0)
        area = float(np.prod(hi - lo))
        if best is None or area < best[0]:
            best = (area, a, lo, hi)
    _, yaw, lo, hi = best
    rm = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    top_center = c0 + rm @ ((lo + hi) / 2)
    f = np.array([np.sin(yaw), -np.cos(yaw)])      # cabinet front (drawer pull) direction
    lat = np.array([np.cos(yaw), np.sin(yaw)])

    # ---- handle bar
    hd = tan & (H > 0.085) & (H < 0.145)
    near = np.linalg.norm(P[:, :2] - top_center, axis=1) < 0.30
    Hp = P[hd & near]
    s = (Hp[:, :2] - top_center) @ f
    Hp, s = Hp[s > 0.08], s[s > 0.08]
    if len(Hp) < 30:
        raise RuntimeError(f"perceive_scene: drawer handle not found ({len(Hp)} tan px in front of the cabinet)")
    bar = Hp[s > s.max() - 0.012]
    lt = (bar[:, :2] - top_center) @ lat
    l_mid = 0.5 * (np.percentile(lt, 3) + np.percentile(lt, 97))
    s_bar = float(np.median((bar[:, :2] - top_center) @ f))
    bar_top_z = float(np.percentile(bar[:, 2], 90))
    bar_xy = top_center + f * s_bar + lat * l_mid
    drawer = {
        "yaw": float(yaw), "front": [float(f[0]), float(f[1])], "lateral": [float(lat[0]), float(lat[1])],
        "top_center": [float(top_center[0]), float(top_center[1]), top_z], "top_z": top_z,
        "top_size": [float(hi[0] - lo[0]), float(hi[1] - lo[1])],
        "bar": [float(bar_xy[0]), float(bar_xy[1]), bar_top_z - 0.009], "bar_top_z": bar_top_z,
        "bar_offset_f": s_bar, "bar_offset_lat": float(l_mid), "bar_span": float(np.ptp(lt)),
        "n_top": int(len(T)), "n_bar": int(len(bar)),
    }

    # ---- mug
    rel = P[:, :2] - top_center
    in_cab = (np.abs(rel @ lat) < 0.17) & (rel @ f > -0.17) & (rel @ f < 0.26)
    mm = (~red) & (H > 0.006) & (H < 0.09) & region & (~in_cab) & (P[:, 1] < 0.1)
    M = P[mm]
    if len(M) < 50:
        raise RuntimeError(f"perceive_scene: mug not found ({len(M)} px 6-90 mm above the table)")
    # keep the biggest spatial cluster (grid occupancy labelling)
    g0 = M[:, :2].min(0)
    ij = np.floor((M[:, :2] - g0) / 0.005).astype(int)
    grid = np.zeros(ij.max(0) + 1, dtype=bool)
    grid[ij[:, 0], ij[:, 1]] = True
    lab, n = label(grid, structure=np.ones((3, 3), dtype=bool))
    ids = lab[ij[:, 0], ij[:, 1]]
    counts = np.bincount(ids, minlength=n + 1)
    counts[0] = 0
    M = M[ids == int(np.argmax(counts))]
    mug_top = float(np.percentile(M[:, 2], 98))
    rim = M[M[:, 2] > mug_top - 0.006]
    center, radius = _robust_circle(rim[:, :2])
    if not (0.02 < radius < 0.045) or np.linalg.norm(center - M[:, :2].mean(0)) > 0.05:
        center = 0.5 * (np.percentile(M[:, :2], 2, axis=0) + np.percentile(M[:, :2], 98, axis=0))
        log.info("mug circle fit rejected", extra={"data": {"radius": radius}})
    dist = np.linalg.norm(M[:, :2] - center, axis=1)
    hpts = M[(dist > 0.040) & (dist < 0.07) & (M[:, 2] < mug_top - 0.008)]
    handle_dir = None
    handle_src = "none"
    if len(hpts) >= 8:
        v = (hpts[:, :2] - center).mean(0)
        if np.linalg.norm(v) > 1e-6:
            handle_dir = (v / np.linalg.norm(v)).tolist()
            handle_src = "seen"
    if handle_dir is None:
        # no handle pixels: the handle hides behind the body, i.e. points away from the cameras
        away = center - np.mean(cam_xy, axis=0)
        handle_dir = (away / np.linalg.norm(away)).tolist()
        handle_src = "occluded"
    mug = {
        "center": [float(center[0]), float(center[1]), float(0.5 * (mug_top + table_z))],
        "top_z": mug_top, "height": float(mug_top - table_z), "radius": float(radius),
        "handle_dir": handle_dir, "handle_src": handle_src, "n_handle": int(len(hpts)), "n": int(len(M)),
    }
    log.info("scene", extra={"data": {"table_z": table_z, "drawer": drawer, "mug": mug}})
    return {"table_z": table_z, "drawer": drawer, "mug": mug,
            "cloud_summary": {"n_points": int(len(P))}}
