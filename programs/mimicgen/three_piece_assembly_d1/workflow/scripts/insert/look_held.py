"""Look at the held part against its seat and say where to put the pads (aligning-held-tool-to-hole).

Run with the part hanging just above the seat and the arm still. The same fused
height map as the survey (every calibrated depth camera, 2 mm cells, highest point
per cell; the wrist camera looks straight down past the part) gives, in one image,
both the seat and the held part, so the hand's own reading error cancels:

* seat  - the base ring's top face (25-50 mm above the table) fitted with the
          square-ring template near the surveyed base;
* held  - piece 1's plate under the pads: cells between the ring top and just
          above the plate top (which hangs below the pads by the grasp's own
          height above the plate top), so the hand and the wall above drop out.

The plate's x is its +x edge less its half size (51 mm): both scene cameras look
from +x, and the -x part of the plate is hidden under the hand (measured: the
extent centre was up to 15 mm off, the edge within 3 mm). Its y is the centre of
its extent when both sides of the wall are seen, else the pads' y (the jaws centre
it there). The answer is the pads' x, y moved by (seat - held),
the correction clipped to ``max_corr_m``; with no usable view of either it returns
the seat itself with ``measured = false``.
"""
import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)

X0, X1, Y0, Y1, RES = 0.15, 1.00, -0.45, 0.45, 0.002
PIX_OFF = 0.5  # pixel centres sit half a pixel in from the corner


def _world(cam: dict) -> tuple[np.ndarray, np.ndarray]:
    depth = np.asarray(cam["depth"], dtype=np.float64)
    if depth.ndim == 3:
        depth = depth[..., 0]
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w) + PIX_OFF, np.arange(h) + PIX_OFF)
    valid = np.isfinite(depth) & (depth > 0.01) & (depth < 4.0)
    pc = np.stack([(us - k[0, 2]) * depth / k[0, 0], (vs - k[1, 2]) * depth / k[1, 1], depth], -1)
    q, t = cam["pose"]["rotation"], cam["pose"]["position"]
    r = Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()
    pts = pc[valid] @ r.T + np.array([t["x"], t["y"], t["z"]])
    return pts, valid


def table_height(points: np.ndarray) -> float:
    z = points[:, 2]
    hist, edges = np.histogram(z, bins=np.arange(z.min(), z.max() + 0.002, 0.001))
    i = int(np.argmax(hist))
    sel = np.abs(z - 0.5 * (edges[i] + edges[i + 1])) < 0.003
    return float(np.median(z[sel]))


def build(cameras: list, min_h: float = 0.004, max_h: float = 0.18) -> tuple[np.ndarray, float]:
    clouds = []
    for cam in cameras:
        pts, _ = _world(cam)
        m = (pts[:, 0] > X0) & (pts[:, 0] < X1) & (pts[:, 1] > Y0) & (pts[:, 1] < Y1)
        clouds.append(pts[m])
    allp = np.concatenate(clouds)
    tz = table_height(allp[allp[:, 2] < np.percentile(allp[:, 2], 60)])
    nx, ny = int(round((X1 - X0) / RES)), int(round((Y1 - Y0) / RES))
    hmap = np.full((nx, ny), -1.0)
    for pts in clouds:
        h = pts[:, 2] - tz
        ix = ((pts[:, 0] - X0) / RES).astype(int)
        iy = ((pts[:, 1] - Y0) / RES).astype(int)
        m = (h < max_h) & (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        np.maximum.at(hmap, (ix[m], iy[m]), np.where(h[m] > min_h, h[m], 0.0))
    hmap[hmap < 0] = np.nan
    return hmap, tz


def _cells_xy(mask: np.ndarray, grid: dict) -> np.ndarray:
    ix, iy = np.nonzero(mask)
    return np.stack([grid["x0"] + (ix + 0.5) * grid["res"], grid["y0"] + (iy + 0.5) * grid["res"]], 1)


def _face_center(xy: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(xy, 1, axis=0), np.percentile(xy, 99, axis=0)
    return 0.5 * (lo + hi)


def _ring_center(xy: np.ndarray, guess: np.ndarray, outer: float = 0.095, inner: float = 0.057) -> np.ndarray:
    """Best square-ring placement: maximise ring cells covered minus cells left outside."""
    best, best_s = guess, -1e9
    for step, span in ((0.002, 0.02), (0.0005, 0.003)):
        c0 = best.copy()
        offs = np.arange(-span, span + 1e-9, step)
        for dx in offs:
            for dy in offs:
                c = c0 + (dx, dy)
                d = np.abs(xy - c)
                m = d.max(1)
                inside = (m <= outer) & (m >= inner)
                s = inside.sum() - (~inside).sum()
                if s > best_s:
                    best_s, best = s, c
    return best




class Output(TypedDict):
    target: dict
    measured: bool
    shift_mm: list
    seat_xy: list
    held_xy: list


def run(ctx: NodeContext, seat: dict, pad: dict, held_hand: dict, plate_top_h: float = 0.035,
        max_corr_m: float = 0.03, min_cells: int = 40, half_m: float = 0.051) -> Output:
    obs = ctx.tool("robot.get_observation")
    cams = obs["cameras"]
    if isinstance(cams, dict):
        cams = list(cams.values())
    hmap, tz = build(cams)
    grid = {"x0": X0, "y0": Y0, "res": RES}
    h = np.nan_to_num(hmap, nan=0.0)
    xy_all = _cells_xy(np.ones_like(h, dtype=bool), grid).reshape(h.shape + (2,))
    s = np.array([float(seat["x"]), float(seat["y"])])
    p = np.array([float(pad["x"]), float(pad["y"])])
    # seat: the ring top near the surveyed base
    near_s = np.abs(xy_all - s).max(-1) < 0.13
    ring = near_s & (h > 0.025) & (h < 0.050)
    # held: the plate top under the pads
    plate_h = float(pad["z"]) - (float(held_hand["z"]) - plate_top_h)
    near_p = np.abs(xy_all - p).max(-1) < 0.075
    plate = near_p & (h > 0.050) & (h < plate_h + 0.008)
    info = {"ring_cells": int(ring.sum()), "plate_cells": int(plate.sum()), "plate_h": plate_h}
    if ring.sum() < min_cells or plate.sum() < min_cells:
        logger.info("held look: too little seen", extra={"data": info})
        return {"target": {"x": float(s[0]), "y": float(s[1]), "z": 0.0}, "measured": False,
                "shift_mm": [0.0, 0.0], "seat_xy": s.tolist(), "held_xy": p.tolist()}
    seat_xy = _ring_center(_cells_xy(ring, grid), s)
    pxy = _cells_xy(plate, grid)
    held = _face_center(pxy)
    held[0] = float(np.percentile(pxy[:, 0], 99.5)) - half_m
    left, right = (pxy[:, 1] < p[1] - 0.02).sum(), (pxy[:, 1] > p[1] + 0.02).sum()
    if min(left, right) < min_cells // 2:
        held[1] = p[1]
    shift = seat_xy - held
    n = float(np.linalg.norm(shift))
    if n > max_corr_m:
        shift *= max_corr_m / n
    tgt = p + shift
    info.update({"seat_xy": seat_xy.tolist(), "held_xy": held.tolist(), "pad_xy": p.tolist(),
                 "shift_mm": (shift * 1000).tolist(), "strips": [int(left), int(right)]})
    logger.info("held look", extra={"data": info})
    return {"target": {"x": float(tgt[0]), "y": float(tgt[1]), "z": 0.0}, "measured": True,
            "shift_mm": (shift * 1000).tolist(), "seat_xy": seat_xy.tolist(), "held_xy": held.tolist()}
