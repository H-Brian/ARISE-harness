"""Find the breads and the basket from the head camera's depth - no prompt, no sim state.

Adapted from perceiving-objects-by-height: every valid depth pixel of the fixed
head camera is lifted to the world, pixels standing between ``min_height_m``
and ``max_height_m`` above the table are rasterised onto a top-down grid, and
connected cells become blobs. The task fixes the basket at (0, -0.2) and every
bread at |x| >= 0.15, so the blob around the basket's known position is the
basket and every other blob of bread size is a bread.

Per bread: the centre of its top surface - the points within ``top_band_m`` of
its highest point (the top of a resting loaf sits over its origin; the
camera-facing side faces bias a plain centroid toward the camera, by 1.5 cm on
a 6 cm cube at the table's edge, enough to land a finger on it), the long
axis of its footprint, its width across that axis and its height. Per basket:
the long axis of its footprint, its rim height and its footprint centre.
"""

from typing import Any, TypedDict

import logging

import numpy as np
from gap import NodeContext
from scipy.ndimage import binary_dilation, label
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)

TABLE_Z = 0.74          # task fact: table top at z = 0.74 m
BASKET_XY = (0.0, -0.2)  # task fact: the basket stands at x = 0, y = -0.2


class Output(TypedDict):
    breads: list
    basket: dict
    n_breads: int
    evidence: str


def _pose_matrix(pose: dict[str, Any]) -> np.ndarray:
    rot, pos = pose["rotation"], pose["position"]
    mat = np.eye(4)
    mat[:3, :3] = Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]]).as_matrix()
    mat[:3, 3] = [pos["x"], pos["y"], pos["z"]]
    return mat


def _camera(observation: dict[str, Any], name: str) -> dict[str, Any] | None:
    cams = (observation or {}).get("cameras") or []
    if isinstance(cams, dict):
        cams = list(cams.values())
    return next((c for c in cams if c.get("name") == name), None)


def _world_points(cam: dict[str, Any]) -> np.ndarray:
    depth = np.asarray(cam["depth"], dtype=np.float64)
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0)
    z = depth[valid]
    cam_pts = np.stack([(us[valid] - k[0, 2]) * z / k[0, 0], (vs[valid] - k[1, 2]) * z / k[1, 1], z], axis=-1)
    m = np.asarray(cam["pose_mat"], dtype=np.float64) if cam.get("pose_mat") is not None else _pose_matrix(cam["pose"])
    return cam_pts @ m[:3, :3].T + m[:3, 3]


def _footprint(xy: np.ndarray) -> tuple[float, float, float, np.ndarray]:
    """Long-axis yaw (rad), length, width and footprint centre of a set of XY points."""
    c = xy.mean(axis=0)
    cov = np.cov((xy - c).T) if len(xy) > 2 else np.eye(2)
    _, vecs = np.linalg.eigh(cov)
    major = vecs[:, 1]
    minor = np.array([-major[1], major[0]])
    a = (xy - c) @ major
    b = (xy - c) @ minor
    a_lo, a_hi = np.percentile(a, [2, 98])
    b_lo, b_hi = np.percentile(b, [2, 98])
    mid = c + major * 0.5 * (a_lo + a_hi) + minor * 0.5 * (b_lo + b_hi)
    return float(np.arctan2(major[1], major[0])), float(a_hi - a_lo), float(b_hi - b_lo), mid


def _box_footprint(xy: np.ndarray) -> tuple[float, float, float, np.ndarray]:
    """Long-axis yaw (rad), length, width and centre of the tightest rectangle around a footprint.

    The breads are boxes and loaves: a near-square slice has no principal axis, and a PCA heading
    there is as likely to lie along its diagonal as along an edge - closing the jaws across a
    diagonal holds the bread by two corners, and it only lets go at full opening, violently. So the
    heading is the one (in 2 degree steps over a quarter turn) whose 2-98 % extents enclose the
    smallest area.
    """
    c = xy.mean(axis=0)
    d = xy - c
    best = None
    for th in np.radians(np.arange(0.0, 90.0, 2.0)):
        u = np.array([np.cos(th), np.sin(th)])
        v = np.array([-u[1], u[0]])
        a_lo, a_hi = np.percentile(d @ u, [2, 98])
        b_lo, b_hi = np.percentile(d @ v, [2, 98])
        area = (a_hi - a_lo) * (b_hi - b_lo)
        if best is None or area < best[0]:
            best = (area, u, v, a_lo, a_hi, b_lo, b_hi)
    _, u, v, a_lo, a_hi, b_lo, b_hi = best
    mid = c + u * 0.5 * (a_lo + a_hi) + v * 0.5 * (b_lo + b_hi)
    la, lb = a_hi - a_lo, b_hi - b_lo
    if lb > la:
        u, la, lb = v, lb, la
    return float(np.arctan2(u[1], u[0])), float(la), float(lb), mid


def _min_area_rect(xy: np.ndarray) -> tuple[float, float, float, np.ndarray]:
    """Long-axis yaw, length, width and centre of the smallest rectangle around a set of XY points."""
    from scipy.spatial import ConvexHull
    hull = xy[ConvexHull(xy).vertices]
    best = None
    for i in range(len(hull)):
        e = hull[(i + 1) % len(hull)] - hull[i]
        n = np.linalg.norm(e)
        if n < 1e-9:
            continue
        u = e / n
        v = np.array([-u[1], u[0]])
        a, b = hull @ u, hull @ v
        area = (a.max() - a.min()) * (b.max() - b.min())
        if best is None or area < best[0]:
            best = (area, u, v, a.min(), a.max(), b.min(), b.max())
    _, u, v, a0, a1, b0, b1 = best
    centre = u * 0.5 * (a0 + a1) + v * 0.5 * (b0 + b1)
    if a1 - a0 < b1 - b0:
        u, (a0, a1), (b0, b1) = v, (b0, b1), (a0, a1)
    return float(np.arctan2(u[1], u[0])), float(a1 - a0), float(b1 - b0), centre


def run(
    ctx: NodeContext,
    observation: dict[str, Any] | None = None,
    camera_name: str = "head_camera",
    basket_cameras: tuple = ("head_camera", "front_camera"),
    min_height_m: float = 0.008,
    max_height_m: float = 0.10,
    cell_m: float = 0.005,
    basket_radius_m: float = 0.095,
    basket_half_length_m: float = 0.097,
    basket_margin_m: float = 0.012,
    contents_radius_m: float = 0.04,
    min_bread_cells: int = 12,
    top_band_m: float = 0.010,
) -> Output:
    if observation is None:
        observation = ctx.tool("robot.get_observation")
    cam = _camera(observation, camera_name)
    if cam is None:
        raise RuntimeError(f"no camera frame named {camera_name!r}")
    bx = np.array(BASKET_XY)

    # The basket: first everything standing inside a disc it always fills (radius ``basket_radius_m``),
    # seen by the head camera and the front camera (the head camera's view ends at the basket's near
    # side; the front camera sees that side); the smallest rectangle around that gives its heading.
    # Its corners reach past the disc (a 19 x 14 cm basket's corners are 12 cm out), so the basket's
    # region is that rectangle grown to the largest basket length (``basket_half_length_m``) plus
    # ``basket_margin_m``; whatever stands inside the region is basket (or bread already in it).
    clouds = []
    for name in basket_cameras:
        c = _camera(observation, name)
        if c is None:
            continue
        q = _world_points(c)
        hq = q[:, 2] - TABLE_Z
        sel = (hq >= min_height_m) & (hq <= max_height_m)
        clouds.append((name, q[sel], hq[sel]))
    basket: dict[str, Any] = {"center": {"x": float(bx[0]), "y": float(bx[1]), "z": TABLE_Z},
                              "yaw": 0.0, "length_m": 0.0, "width_m": 0.0, "rim_height_m": 0.09,
                              "half_a_m": basket_radius_m + basket_margin_m,
                              "half_b_m": basket_radius_m + basket_margin_m, "seen": False}
    # The basket is put at (0, -0.2), but a bad pass can shove it: re-centre the disc on the fitted
    # rectangle until it stops moving, and report the centre actually seen.
    allpts = np.concatenate([q for _, q, _ in clouds]) if clouds else np.zeros((0, 3))
    disc = allpts[:0]
    for _ in range(4):
        disc = allpts[np.hypot(allpts[:, 0] - bx[0], allpts[:, 1] - bx[1]) <= basket_radius_m]
        if len(disc) <= 50:
            break
        yaw, length, width, mid = _min_area_rect(disc[:, :2])
        moved = float(np.linalg.norm(mid - bx))
        bx = mid
        if moved < 0.003:
            break
    basket["center"] = {"x": float(bx[0]), "y": float(bx[1]), "z": TABLE_Z}
    if len(disc) > 50:
        half_a = max(0.5 * length, basket_half_length_m) + basket_margin_m
        half_b = min(0.5 * width + basket_margin_m, basket_half_length_m + basket_margin_m)
        u = np.array([np.cos(yaw), np.sin(yaw)])
        v = np.array([-u[1], u[0]])

        def inside(q: np.ndarray) -> np.ndarray:
            d = q[:, :2] - bx
            return (np.abs(d @ u) <= half_a) & (np.abs(d @ v) <= half_b)

        region = np.concatenate([q[inside(q)] for _, q, _ in clouds])
        yaw, length, width, mid = _min_area_rect(region[:, :2])
        heads = [hq[inside(q)] for name, q, hq in clouds if name == camera_name]
        bh = heads[0] if heads and len(heads[0]) else region[:, 2] - TABLE_Z
        # What already lies in the basket: the top of whatever stands within ``contents_radius_m`` of
        # its centre, clear of the (sloping) walls - the floor when it is empty, a bread's top when
        # one is in it.
        uu = np.array([np.cos(yaw), np.sin(yaw)])
        vv = np.array([-uu[1], uu[0]])
        inner_pts = [q for name, q, _ in clouds if name == camera_name]
        contents = TABLE_Z
        if inner_pts:
            q = inner_pts[0]
            dq = q[:, :2] - mid
            sel = np.hypot(dq[:, 0], dq[:, 1]) <= contents_radius_m
            if sel.sum() >= 20:
                contents = float(np.percentile(q[sel, 2], 98))
        basket.update({"yaw": yaw, "length_m": length, "width_m": width,
                       "rim_height_m": float(np.percentile(bh, 98)),
                       "contents_top_m": contents - TABLE_Z,
                       "half_a_m": float(half_a), "half_b_m": float(half_b), "region_yaw": float(np.arctan2(u[1], u[0])),
                       "footprint_center": {"x": float(mid[0]), "y": float(mid[1])}, "seen": True})
    else:
        def inside(q: np.ndarray) -> np.ndarray:
            return np.hypot(q[:, 0] - bx[0], q[:, 1] - bx[1]) <= basket_radius_m

    # The breads: blobs standing on the table outside the basket's region.
    pts = _world_points(cam)
    h = pts[:, 2] - TABLE_Z
    keep = (h >= min_height_m) & (h <= max_height_m) & (np.abs(pts[:, 0]) < 0.42) & \
           (pts[:, 1] > -0.40) & (pts[:, 1] < 0.20)
    pts, h = pts[keep], h[keep]
    out = ~inside(pts)
    pts, h = pts[out], h[out]

    blobs = []
    if len(pts):
        x0, y0 = -0.42, -0.40
        ix = ((pts[:, 0] - x0) / cell_m).astype(int)
        iy = ((pts[:, 1] - y0) / cell_m).astype(int)
        grid = np.zeros((int(0.84 / cell_m) + 2, int(0.60 / cell_m) + 2), dtype=bool)
        grid[ix, iy] = True
        labels, n_lab = label(binary_dilation(grid, iterations=1), structure=np.ones((3, 3), dtype=bool))
        pix_lab = labels[ix, iy]
        for lab in range(1, n_lab + 1):
            sel = pix_lab == lab
            n_cells = int(np.unique(ix[sel] * 100000 + iy[sel]).size)
            if n_cells < min_bread_cells:
                continue
            blobs.append({"pts": pts[sel], "h": h[sel], "n_cells": n_cells,
                          "top": float(np.percentile(h[sel], 98))})

    breads = []
    for b in blobs:
        p, hh = b["pts"], b["h"]
        top = b["top"]
        upper = p[hh >= top - top_band_m]
        if len(upper) < 5:
            upper = p[hh >= 0.7 * top]
        yaw, length, width, _ = _box_footprint(p[:, :2])
        uc = upper[:, :2].mean(axis=0)
        if length > 0.16 or width > 0.16:
            logger.warning("blob at (%.3f, %.3f) is %.0f x %.0f mm - too big for one bread, skipped",
                           uc[0], uc[1], length * 1000, width * 1000)
            continue
        breads.append({"center": {"x": float(uc[0]), "y": float(uc[1]), "z": TABLE_Z + 0.5 * top},
                       "yaw": yaw, "length_m": length, "width_m": width, "height_m": top,
                       "n_points": int(len(p))})
    breads.sort(key=lambda d: abs(d["center"]["x"]))
    ev = (f"{len(breads)} bread(s): " + ", ".join(
        f"({d['center']['x']:.3f},{d['center']['y']:.3f}) {d['length_m']*1000:.0f}x{d['width_m']*1000:.0f}"
        f"x{d['height_m']*1000:.0f}mm yaw {np.degrees(d['yaw']):.0f}" for d in breads)
        + f"; basket yaw {np.degrees(basket['yaw']):.0f} rim {basket['rim_height_m']*1000:.0f}mm "
        f"{basket['length_m']*1000:.0f}x{basket['width_m']*1000:.0f}mm")
    logger.info("perceive_scene", extra={"data": {"evidence": ev}})
    return {"breads": breads, "basket": basket, "n_breads": len(breads), "evidence": ev}
