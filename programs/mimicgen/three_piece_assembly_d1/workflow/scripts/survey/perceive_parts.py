"""Survey the table by depth alone and locate the base, piece 1 and piece 2.

perceiving-support-surfaces + perceiving-objects-by-height, specialised to three
known parts. Every calibrated depth camera (the two scene cameras and the wrist
camera looking straight down from the survey pose) is back-projected into the
robot-base frame; the table plane is the dominant height peak; every 2 mm cell
keeps the highest point any camera saw there. Cells standing more than 1 cm
above the table form connected blobs, classed by top height - the base ring tops
out near 38 mm, piece 1's centre wall near 103 mm, piece 2's knob near 161 mm.
Each part is placed from the face that pins its centre:

* base    - its ring top, fitted with a square-ring template (outer 190 mm,
            inner 114 mm) by a sub-cell search, so a hidden side cannot pull it;
* piece 1 - the top face of its centre wall (34 x 102 mm, long axis = heading);
* piece 2 - the top face of its knob (40 x 40 mm).

Once piece 1 sits in the base the two merge into one blob topped by the wall,
which is exactly the face wanted, so the same code serves the second survey
(`need_base: false`), and
from a low vantage that may not see piece 2 (`need_piece2: false`); `near`
picks, among wall-topped blobs, the one closest to where piece 1 was put. Raises with what it saw when a part is missing.
"""
import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.ndimage import binary_dilation, binary_opening, label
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


def locate(hmap: np.ndarray, grid: dict, need_base: bool = True, need_piece2: bool = True,
           near: Any = None) -> dict:
    h = np.nan_to_num(hmap, nan=0.0)
    occ = binary_opening(h > 0.010, iterations=2)
    lab, n = label(occ, structure=np.ones((3, 3), bool))
    blobs = []
    for i in range(1, n + 1):
        m = lab == i
        if m.sum() < 150:
            continue
        top = float(np.percentile(h[m], 99.5))
        blobs.append({"mask": m, "top": top, "cells": int(m.sum())})
    out: dict[str, Any] = {"blobs": [{"top": b["top"], "cells": b["cells"],
                                      "center": _face_center(_cells_xy(b["mask"], grid)).tolist()} for b in blobs]}

    def pick(lo, hi, near_xy=None):
        c = [b for b in blobs if lo <= b["top"] <= hi]
        if not c:
            return None
        if near_xy is not None:
            return min(c, key=lambda b: float(np.linalg.norm(_face_center(_cells_xy(b["mask"], grid)) - near_xy)))
        return max(c, key=lambda b: b["cells"])

    near_xy = None if near is None else np.array([float(near["x"]), float(near["y"])])
    base, p1, p2 = pick(0.025, 0.060), pick(0.085, 0.135, near_xy), pick(0.140, 0.190)
    if p2 is None:
        # a far scene camera can sample the knob in stripes the opening erases (the
        # knob then joins no blob). Nothing else stands 140-190 mm tall, so take the
        # knob straight from the raw cells in that band, grouped across the stripes
        knob = (h > 0.140) & (h < 0.190)
        klab, kn = label(binary_dilation(knob, iterations=3), structure=np.ones((3, 3), bool))
        if kn:
            sizes = np.bincount(klab[knob], minlength=kn + 1)
            k = int(np.argmax(sizes))
            if sizes[k] >= 40:
                km = knob & (klab == k)
                p2 = {"mask": km, "top": float(np.percentile(h[km], 99.5)), "cells": int(km.sum())}
    if p1 is None or (need_piece2 and p2 is None) or (need_base and base is None):
        raise RuntimeError(f"parts not all found: blobs={out['blobs']}")
    if base is not None:
        # base ring top face
        bm = base["mask"] & (h > base["top"] - 0.010)
        bxy = _cells_xy(bm, grid)
        out["base_xy"] = _ring_center(bxy, _face_center(bxy)).tolist()
    # piece 1 wall top face
    wm = p1["mask"] & (h > p1["top"] - 0.008)
    wxy = _cells_xy(wm, grid)
    out["piece1_xy"] = _face_center(wxy).tolist()
    cov = np.cov((wxy - wxy.mean(0)).T)
    ev, evec = np.linalg.eigh(cov)
    out["piece1_heading_deg"] = float(np.degrees(np.arctan2(evec[1, 1], evec[0, 1])))
    # piece 2 knob top face
    if p2 is not None:
        km = p2["mask"] & (h > p2["top"] - 0.008)
        out["piece2_xy"] = _face_center(_cells_xy(km, grid)).tolist()
    out["tops"] = [base["top"] if base else 0.0, p1["top"], p2["top"] if p2 else 0.0]
    return out




class Output(TypedDict):
    base: dict
    piece1: dict
    piece2: dict
    piece1_heading_deg: float
    tops: list
    table_z: float
    blobs: list


def _v3(xy: list, top: float) -> dict:
    return {"x": float(xy[0]), "y": float(xy[1]), "z": float(top)}


def run(ctx: NodeContext, need_base: bool = True, need_piece2: bool = True, near: dict | None = None) -> Output:
    """Positions are Vec3s in the robot-base frame: x, y of the part centre, z = its top above the table."""
    obs = ctx.tool("robot.get_observation")
    cams = obs["cameras"]
    if isinstance(cams, dict):
        cams = list(cams.values())
    hmap, tz = build(cams)
    res = locate(hmap, {"x0": X0, "y0": Y0, "res": RES}, need_base=need_base, need_piece2=need_piece2,
                 near=near)
    logger.info("parts", extra={"data": {k: v for k, v in res.items() if k != "blobs"} | {"table_z": tz}})
    tops = res["tops"]
    return {"base": _v3(res.get("base_xy", [0.0, 0.0]), tops[0]), "piece1": _v3(res["piece1_xy"], tops[1]),
            "piece2": _v3(res.get("piece2_xy", [0.0, 0.0]), tops[2]), "piece1_heading_deg": res["piece1_heading_deg"],
            "tops": tops, "table_z": float(tz), "blobs": res["blobs"]}
