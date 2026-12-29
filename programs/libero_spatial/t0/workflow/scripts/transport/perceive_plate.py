"""Re-locate the plate in the agentview depth once the bowl is lifted.

A bowl that leaned on the plate can drag or tip the plate while it is lifted, so
the plate is found again (circle vote over the 4-24 mm height band, near the first
estimate, away from the ramekin and the other bowl) before the bowl is carried to
it. Also reads whether the plate lies upside down: a plate the right way up is
lowest at its centre (~7 mm), an upturned one highest there (~14 mm).
"""
import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    plate_xy: dict
    plate_flipped: bool
    plate_surface_h: float


def _world(cam):
    dep = np.asarray(cam["depth"], dtype=np.float64)
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = dep.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    c = np.stack([(us - k[0, 2]) * dep / k[0, 0], (vs - k[1, 2]) * dep / k[1, 1], dep], -1)
    p = cam["pose"]
    m = Rotation.from_quat([p["rotation"][a] for a in "xyzw"]).as_matrix()
    out = c @ m.T + np.array([p["position"][a] for a in "xyz"])
    out[~(np.isfinite(dep) & (dep > 0))] = np.nan
    return out


def _hough(pts, rmin, rmax, cell=0.003):
    lo = pts.min(0) - rmax - 0.01
    n = np.ceil((pts.max(0) + rmax + 0.01 - lo) / cell).astype(int) + 1
    acc = np.zeros(n)
    ang = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    for r in np.linspace(rmin, rmax, 4):
        c = (pts[:, None, :] + np.stack([np.cos(ang), np.sin(ang)], 1)[None] * r).reshape(-1, 2)
        ij = ((c - lo) / cell).astype(int)
        np.add.at(acc, (ij[:, 0], ij[:, 1]), 1)
    acc = gaussian_filter(acc, 1.5)
    i, j = np.unravel_index(np.argmax(acc), acc.shape)
    return lo + np.array([i, j]) * cell, float(acc[i, j])


def profile(W, table_z, c):
    h = W[..., 2] - table_z
    d = np.linalg.norm(W[..., :2] - c, axis=-1)
    cen = h[(d < 0.025) & np.isfinite(h)]
    ring = h[(d > 0.05) & (d < 0.065) & np.isfinite(h)]
    ch = float(np.median(cen)) if cen.size > 20 else 0.007
    rh = float(np.median(ring)) if ring.size > 20 else 0.012
    return ch, rh


def run(ctx: NodeContext, observation: dict[str, Any], plate_xy: dict, table_z: float,
        ramekin_xy: dict, other_bowl_xy: dict, camera_name: str = "agentview", search_m: float = 0.15) -> Output:
    prior = np.array([plate_xy["x"], plate_xy["y"]])
    cam = next(c for c in observation["cameras"] if c.get("name") == camera_name)
    W = _world(cam)
    h = W[..., 2] - float(table_z)
    P = W[..., :2]
    sel = np.isfinite(h) & (h > 0.004) & (h < 0.024) & (np.linalg.norm(P - prior, axis=-1) < search_m + 0.07)
    for o, r in ((ramekin_xy, 0.06), (other_bowl_xy, 0.07)):
        sel &= np.linalg.norm(P - np.array([o["x"], o["y"]]), axis=-1) > r
    pts = P[sel]
    plate, votes = prior, 0.0
    if len(pts) >= 200:
        cand, votes = _hough(pts, 0.055, 0.07)
        if np.linalg.norm(cand - prior) < search_m and votes > 120:
            plate = cand
    ch, rh = profile(W, float(table_z), plate)
    if ch > 0.03:   # something above the plate centre (the plate came up with the bowl): keep the prior
        ch, rh, plate = 0.007, 0.012, prior
    flipped = bool(ch > 0.011 and ch > rh + 0.002)
    log.info("plate", extra={"data": {"prior": prior.tolist(), "plate": plate.tolist(), "votes": votes,
                                      "moved_m": float(np.linalg.norm(plate - prior)), "center_h": ch,
                                      "ring_h": rh, "flipped": flipped}})
    return {"plate_xy": {"x": float(plate[0]), "y": float(plate[1]), "z": float(table_z)},
            "plate_flipped": flipped, "plate_surface_h": ch}
