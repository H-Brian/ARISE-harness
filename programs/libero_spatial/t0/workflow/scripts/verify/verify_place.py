"""Check the goal by looking: is the bowl resting on the plate, centred?

LIBERO's on(bowl, plate) needs the bowl touching the plate with its centre within
3 cm of the plate's. With the hand backed off, the agentview depth should show a
bowl rim (~53 mm radius) standing 45-80 mm above the table near the plate centre
(rim on a plate is ~58 mm up). The rim circle is found by the same Hough vote as
perception; the bowl counts as placed when its rim centre is within `max_offset_m` (15 mm; LIBERO allows 30 mm
for the base, and a well placed bowl reads <= 11 mm in 90 % of cases) of the plate centre estimated
before the place. A bowl held tilted on an upturned
plate (route "hold") is not released and is not re-checked here.
"""
import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    offset_m: float
    votes: float
    correction: dict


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


def run(ctx: NodeContext, observation: dict[str, Any], plate_xy: dict, table_z: float, route: str = "release",
        camera_name: str = "agentview", max_offset_m: float = 0.015, min_votes: float = 80.0,
        max_nudge_m: float = 0.09, correction_gain: float = 1.4) -> Output:
    if route == "hold":   # bowl kept in hand on an upturned plate
        log.info("verify", extra={"data": {"route": "ok", "why": "held on an upturned plate"}})
        return {"route": "ok", "offset_m": 0.0, "votes": 0.0, "correction": {"x": 0.0, "y": 0.0, "z": 0.0}}
    plate = np.array([plate_xy["x"], plate_xy["y"]])
    cam = next(c for c in observation["cameras"] if c.get("name") == camera_name)
    W = _world(cam)
    h = W[..., 2] - float(table_z)
    P = W[..., :2]
    sel = np.isfinite(h) & (h > 0.045) & (h < 0.08) & (np.linalg.norm(P - plate, axis=-1) < 0.13)
    pts = P[sel]
    if len(pts) < 100:
        log.info("verify", extra={"data": {"route": "retry", "why": "no bowl rim on the plate", "n": int(len(pts))}})
        return {"route": "regrasp", "offset_m": 1.0, "votes": 0.0, "correction": {"x": 0.0, "y": 0.0, "z": 0.0}}
    c, v = _hough(pts, 0.049, 0.056)
    off = float(np.linalg.norm(c - plate))
    ok = off <= max_offset_m and v >= min_votes
    # a small miss is fixed in place: the open jaws are still around the wall, so re-close and shift
    route = "ok" if ok else ("nudge" if (v >= min_votes and off <= max_nudge_m) else "regrasp")
    # an off-centre bowl rests tilted on the plate's sloped rim, so its rim circle reads ~40 % closer
    # to the plate centre than its base (measured with deliberately offset placements): over-correct
    corr = correction_gain * (plate - c)
    if np.linalg.norm(corr) > 0.08:
        corr *= 0.08 / np.linalg.norm(corr)
    log.info("verify", extra={"data": {"route": route, "bowl": c.tolist(), "plate": plate.tolist(),
                                       "offset_m": off, "votes": v, "n": int(len(pts))}})
    return {"route": route, "offset_m": off, "votes": v,
            "correction": {"x": float(corr[0]), "y": float(corr[1]), "z": 0.0}}
