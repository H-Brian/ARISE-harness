"""Locate the bowl and the stove's burner plate from the agentview RGB-D frame.

Adapted from perceiving-objects-by-height: every valid depth pixel is
back-projected to the robot-base frame, its height above the fitted table
plane computed, and pixels inside a height band are grouped into blobs - here
in a top-down XY occupancy grid (5 mm cells) rather than in the image, because
from the agentview the bowl touches the plate and the wine bottle in the image
but not on the table.

* Bowl: band 25-80 mm (above the 19 mm plate and the 20 mm cream cheese), a
  blob 70-140 mm across both ways with its top 35-70 mm above the table. Its
  rim (points within 8 mm of the top) is fit with a circle -> centre, outer
  rim radius, rim height.
* Stove: band 6-40 mm, a blob 160-230 mm across both ways whose top is the
  burner plate (~30 mm above the table). The plate's front edge (largest x,
  facing the camera) and its two side edges are always visible; its centre is
  front edge - half its measured depth (bounded by the nominal 95 mm half side).
"""
from typing import Any, TypedDict
import logging

import numpy as np
from gap import NodeContext
from scipy.ndimage import label
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    bowl_obb: dict
    bowl_center: dict
    bowl_radius: float
    bowl_top_z: float
    stove_obb: dict
    stove_center: dict
    stove_top_z: float
    table_z: float
    grasp_side_deg: float
    side_clearance_m: dict
    evidence: str


def _frame(observation: Any, name: str) -> dict:
    cams = observation.get("cameras") or []
    if isinstance(cams, dict):
        cams = list(cams.values())
    for c in cams:
        if c.get("name") == name:
            return c
    raise RuntimeError(f"no camera named {name}")


def _points(cam: dict) -> np.ndarray:
    dep = np.asarray(cam["depth"], dtype=np.float64)
    K = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = dep.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(dep) & (dep > 0) & (dep < 3.0)
    pc = np.stack([(us - K[0, 2]) * dep / K[0, 0], (vs - K[1, 2]) * dep / K[1, 1], dep], -1)
    r, p = cam["pose"]["rotation"], cam["pose"]["position"]
    R = Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix()
    t = np.array([p["x"], p["y"], p["z"]])
    return (pc @ R.T + t)[valid]


def _blobs(Q: np.ndarray, g: float = 0.005, x0: float = 0.10, y0: float = -0.50) -> tuple[np.ndarray, int]:
    ix = np.clip(((Q[:, 0] - x0) / g).astype(int), 0, int(0.9 / g))
    iy = np.clip(((Q[:, 1] - y0) / g).astype(int), 0, int(1.0 / g))
    occ = np.zeros((int(0.9 / g) + 1, int(1.0 / g) + 1), bool)
    occ[ix, iy] = True
    lab, n = label(occ, structure=np.ones((3, 3)))
    return lab[ix, iy], n


def _obb(center, half) -> dict:
    return {"center": {"x": float(center[0]), "y": float(center[1]), "z": float(center[2])},
            "extent": {"x": float(half[0]), "y": float(half[1]), "z": float(half[2])},
            "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0}}


def run(ctx: NodeContext, observation: Any, camera_name: str = "agentview",
        bowl_prior_xy: Any = (0.57, 0.0), stove_prior_xy: Any = (0.40, 0.21),
        side_min_clearance_m: float = 0.06) -> Output:
    P = _points(_frame(observation, camera_name))
    roi = (P[:, 0] > 0.10) & (P[:, 0] < 0.95) & (np.abs(P[:, 1]) < 0.48)
    tz = P[roi & (P[:, 2] > -0.04) & (P[:, 2] < 0.01), 2]
    if len(tz) < 1000:
        raise RuntimeError(f"table not found: only {len(tz)} points near z=-0.012")
    hist, edges = np.histogram(tz, bins=100)
    k = int(np.argmax(hist))
    table = float(np.median(tz[(tz >= edges[max(k - 1, 0)]) & (tz <= edges[min(k + 2, 100)])]))
    H = P[:, 2] - table

    # ---- bowl
    sel = roi & (H > 0.025) & (H < 0.08)
    Q, HQ = P[sel], H[sel]
    lab, n = _blobs(Q)
    bowls = []
    for i in range(1, n + 1):
        m = lab == i
        if m.sum() < 150:
            continue
        p, hh = Q[m], HQ[m]
        ext = p[:, :2].max(0) - p[:, :2].min(0)
        top = float(np.percentile(hh, 99))
        if not (0.07 < ext.min() and ext.max() < 0.14 and 0.035 < top < 0.07):
            continue
        rim = p[hh > top - 0.008]
        A = np.c_[2 * rim[:, 0], 2 * rim[:, 1], np.ones(len(rim))]
        c, *_ = np.linalg.lstsq(A, (rim[:, :2] ** 2).sum(1), rcond=None)
        rad = float(np.sqrt(c[2] + c[0] ** 2 + c[1] ** 2))
        if not 0.035 < rad < 0.065:
            continue
        d = float(np.hypot(c[0] - bowl_prior_xy[0], c[1] - bowl_prior_xy[1]))
        bowls.append((d, c[:2], rad, top, ext, int(m.sum())))
    if not bowls:
        raise RuntimeError("bowl not found: no 70-140 mm blob 35-70 mm tall with a circular rim")
    bowls.sort(key=lambda b: b[0])
    _, bc, br, btop, bext, bn = bowls[0]

    # ---- stove burner plate
    sel = roi & (H > 0.006) & (H < 0.04)
    Q, HQ = P[sel], H[sel]
    lab, n = _blobs(Q)
    stoves = []
    for i in range(1, n + 1):
        m = lab == i
        if m.sum() < 500:
            continue
        p, hh = Q[m], HQ[m]
        plate = p[(hh > 0.024) & (hh < 0.036)]
        if len(plate) < 300:
            continue
        lo, hi = np.percentile(plate[:, :2], 0.5, axis=0), np.percentile(plate[:, :2], 99.5, axis=0)
        ext = hi - lo
        if not (0.15 < ext[0] < 0.23 and 0.15 < ext[1] < 0.23):
            continue
        cx = hi[0] - min(0.5 * ext[0], 0.095)
        cy = 0.5 * (lo[1] + hi[1])
        top = float(np.median(plate[:, 2]))
        d = float(np.hypot(cx - stove_prior_xy[0], cy - stove_prior_xy[1]))
        stoves.append((d, np.array([cx, cy]), top, ext, len(plate)))
    if not stoves:
        raise RuntimeError("stove not found: no 150-230 mm square plate ~30 mm above the table")
    stoves.sort(key=lambda s: s[0])
    _, sc, stop, sext, sn = stoves[0]

    # ---- refine the bowl from the top-down wrist camera (if it sees the rim)
    wrist = None
    try:
        W = _points(_frame(observation, "robot0_eye_in_hand"))
        Hw = W[:, 2] - table
        near = np.hypot(W[:, 0] - bc[0], W[:, 1] - bc[1]) < br + 0.03
        cand = W[near & (Hw > 0.025) & (Hw < 0.08)]
        if len(cand) > 300:
            hw = cand[:, 2] - table
            wtop = float(np.percentile(hw, 99))
            rim = cand[hw > wtop - 0.006]
            A = np.c_[2 * rim[:, 0], 2 * rim[:, 1], np.ones(len(rim))]
            c, *_ = np.linalg.lstsq(A, (rim[:, :2] ** 2).sum(1), rcond=None)
            rad = float(np.sqrt(c[2] + c[0] ** 2 + c[1] ** 2))
            ang = np.arctan2(rim[:, 1] - c[1], rim[:, 0] - c[0])
            cover = len(np.unique(np.floor((ang + np.pi) / (np.pi / 18)))) / 36.0
            wrist = (c[:2], rad, wtop, len(rim), cover)
    except Exception as e:  # noqa
        log.info("wrist refine failed", extra={"data": {"err": repr(e)}})
    agent_bc = bc.copy()
    if wrist is not None and 0.04 < wrist[1] < 0.065 and wrist[4] > 0.8 and np.hypot(*(wrist[0] - bc)) < 0.02:
        bc, br = wrist[0], wrist[1]
    ev_w = ("none" if wrist is None else
            f"wrist centre=({wrist[0][0]:.4f},{wrist[0][1]:.4f}) r={wrist[1]:.4f} top={table + wrist[2]:.4f} n={wrist[3]} cover={wrist[4]:.2f}")
    log.info("bowl fits", extra={"data": {"agent": [float(agent_bc[0]), float(agent_bc[1])], "wrist": ev_w}})
    # ---- grasp side: the +y rim (towards the stove, away from the wine bottle,
    # whose neck the hand met on the -y side: 13/200 servo stalls), unless
    # something tall stands within side_min_clearance_m of that rim point and
    # the -y rim is clearer. Clearance = XY distance from the jaw's outer
    # reach around that rim point to any point standing > 60 mm above the table.
    tall = P[roi & (H > 0.06) & (H < 0.30) & (np.hypot(P[:, 0] - bc[0], P[:, 1] - bc[1]) > br + 0.01)]
    clear = {}
    for side in (-90.0, 90.0):
        th = np.radians(side)
        g = bc + (br - 0.006) * np.array([np.cos(th), np.sin(th)])
        clear[str(int(side))] = float(np.min(np.hypot(tall[:, 0] - g[0], tall[:, 1] - g[1]))) if len(tall) else 1.0
    side = 90.0 if clear["90"] >= side_min_clearance_m or clear["90"] >= clear["-90"] else -90.0
    log.info("grasp side", extra={"data": {"clearance": clear, "side": side}})

    ev = (f"table z={table:.4f}; bowl centre=({bc[0]:.4f},{bc[1]:.4f}) r={br:.4f} top z={table + btop:.4f} "
          f"ext={bext.round(3).tolist()} n={bn}; stove plate centre=({sc[0]:.4f},{sc[1]:.4f}) top z={stop:.4f} "
          f"ext={sext.round(3).tolist()} n={sn}; {len(bowls)} bowl / {len(stoves)} stove candidates")
    log.info("perceived", extra={"data": {"evidence": ev}})
    return {
        "route": "found",
        "bowl_obb": _obb([bc[0], bc[1], table + 0.5 * btop], [br, br, 0.5 * btop]),
        "bowl_center": {"x": float(bc[0]), "y": float(bc[1]), "z": float(table + btop)},
        "bowl_radius": br,
        "bowl_top_z": float(table + btop),
        "stove_obb": _obb([sc[0], sc[1], 0.5 * (table + stop)], [0.5 * sext[0], 0.5 * sext[1], 0.5 * (stop - table)]),
        "stove_center": {"x": float(sc[0]), "y": float(sc[1]), "z": float(stop)},
        "stove_top_z": float(stop),
        "table_z": table,
        "grasp_side_deg": side,
        "side_clearance_m": clear,
        "evidence": ev,
    }
