"""Survey: find the tape ring (fixed scene camera, by height above the mat) and the open top drawer
(right wrist camera at home, by depth geometry). Adapted from perceiving-objects-by-height (height band +
connected blobs) and locating-fixture-faces (front face of a fixture from depth).

Tape: depth pixels 12-45 mm above the fitted mat in the tape workspace, grouped into blobs; the ring is the
largest blob whose footprint is 70-130 mm; centre = footprint box centre, outer diameter = footprint size.
Drawer: the drawer front is the dominant vertical x-peak of mid-height points; its y-span gives the drawer's
centre line; the rim is the front panel's top; the housing front is the front edge of the horizontal housing
top above the rim. Every number comes from camera depth.
"""
from typing import Any, TypedDict
import logging
import numpy as np
from gap import NodeContext
from scipy.ndimage import binary_opening, label
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    tape: dict
    drawer: dict
    evidence: str


def _cam(obs, name):
    cams = obs.get("cameras") or []
    if isinstance(cams, dict):
        cams = list(cams.values())
    return next((c for c in cams if c.get("name") == name), None)


def _world(c):
    d = np.asarray(c["depth"], dtype=np.float64)
    K = np.asarray(c["intrinsics"], dtype=np.float64)
    h, w = d.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    v = np.isfinite(d) & (d > 0)
    d = np.where(v, d, 0.0)
    cam = np.stack([(us - K[0, 2]) * d / K[0, 0], (vs - K[1, 2]) * d / K[1, 1], d], -1)
    q, p = c["pose"]["rotation"], c["pose"]["position"]
    R = Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()
    return cam @ R.T + np.array([p["x"], p["y"], p["z"]]), v


def find_tape(c, roi):
    W, v = _world(c)
    (x0, x1), (y0, y1) = roi
    inroi = v & (W[..., 0] > x0) & (W[..., 0] < x1) & (W[..., 1] > y0) & (W[..., 1] < y1) & (np.abs(W[..., 2]) < 0.1)
    if inroi.sum() < 500:
        return None, "too few depth points on the mat"
    zt = float(np.median(W[..., 2][inroi]))
    hgt = W[..., 2] - zt
    m = inroi & (hgt > 0.012) & (hgt < 0.045)
    m = binary_opening(m, iterations=1)
    lab, n = label(m, structure=np.ones((3, 3), dtype=bool))
    cands = []
    for i in range(1, n + 1):
        mm = lab == i
        if mm.sum() < 60:
            continue
        P = W[mm]
        lo, hi = np.percentile(P[:, :2], 1, axis=0), np.percentile(P[:, :2], 99, axis=0)
        ext = hi - lo
        if not (0.07 <= ext.max() <= 0.13 and ext.min() >= 0.06):
            continue
        top = float(np.percentile(P[:, 2] - zt, 97))
        cands.append({"n": int(mm.sum()), "center": ((lo + hi) / 2).tolist(), "od": float(ext.mean()), "top_h": top})
    if not cands:
        return None, f"no ring-sized blob 12-45 mm above the mat ({n} blobs)"
    best = max(cands, key=lambda d: d["n"])
    best["table_z"] = zt
    best["n_candidates"] = len(cands)
    return best, ""


def find_drawer(c):
    W, v = _world(c)
    m = v & (W[..., 0] > 0.26) & (W[..., 0] < 0.80) & (W[..., 1] > -0.72) & (W[..., 1] < -0.34) & (W[..., 2] > 0.03) & (W[..., 2] < 0.22)
    P = W[m]
    band = P[(P[:, 2] > 0.10) & (P[:, 2] < 0.14) & (P[:, 0] < 0.46)]
    if len(band) < 2000:
        return None, f"only {len(band)} mid-height points in the drawer volume"
    hx, ex = np.histogram(band[:, 0], bins=np.arange(0.26, 0.46, 0.002))
    sm = np.convolve(hx, np.ones(3) / 3, mode="same")
    x_f0 = ex[int(np.argmax(sm))] + 0.001
    face = band[np.abs(band[:, 0] - x_f0) < 0.006]
    x_f = float(np.median(face[:, 0]))
    face = band[np.abs(band[:, 0] - x_f) < 0.005]
    if len(face) < 1500:
        return None, f"drawer front face too small ({len(face)} px)"
    y_lo, y_hi = np.percentile(face[:, 1], [0.5, 99.5])
    span = (P[:, 1] > y_lo + 0.01) & (P[:, 1] < y_hi - 0.01)
    fz = P[(np.abs(P[:, 0] - x_f) < 0.012) & span]
    rim_z = float(np.percentile(fz[:, 2], 99.5))
    hp = P[span & (P[:, 0] > x_f + 0.08) & (P[:, 2] > rim_z + 0.004)]
    if len(hp) < 300:
        return None, "housing top not seen"
    hz, ez = np.histogram(hp[:, 2], bins=np.arange(rim_z, 0.22, 0.002))
    top_z = float(ez[int(np.argmax(hz))] + 0.001)
    tt = hp[np.abs(hp[:, 2] - top_z) < 0.004]
    x_h = float(np.percentile(tt[:, 0], 1.0))
    inner = P[(P[:, 0] > x_f + 0.03) & (P[:, 0] < x_h - 0.01) & (P[:, 1] > y_lo + 0.03) & (P[:, 1] < y_hi - 0.03) & (P[:, 2] < rim_z - 0.02)]
    floor_z = float(np.median(inner[:, 2])) if len(inner) > 20 else rim_z - 0.062
    width = float(y_hi - y_lo)
    if not (0.10 < width < 0.19 and 0.09 < x_h - x_f < 0.20):
        return None, f"implausible drawer: width {width*1000:.0f} mm, opening {1000*(x_h-x_f):.0f} mm"
    return {"x_front": x_f, "x_housing": x_h, "y_center": float(y_lo + y_hi) / 2, "width": width,
            "rim_z": rim_z, "top_z": top_z, "floor_z": floor_z, "opening_seen": x_h - x_f}, ""


def run(ctx: NodeContext, observation: dict, tape_camera: str = "zed_left", drawer_camera: str = "right_wrist",
        tape_roi: Any = ((0.22, 0.47), (-0.27, 0.05)), need_drawer: bool = True) -> Output:
    tc = _cam(observation, tape_camera)
    dc = _cam(observation, drawer_camera)
    tape, why_t = find_tape(tc, tape_roi) if tc is not None else (None, "no tape camera")
    if need_drawer:
        drawer, why_d = find_drawer(dc) if dc is not None else (None, "no drawer camera")
    else:
        drawer, why_d = {"skipped": True}, ""
    log.info("survey", extra={"data": {"tape": tape, "drawer": drawer, "why_t": why_t, "why_d": why_d}})
    if tape is None or drawer is None:
        return {"route": "not_found", "tape": tape or {}, "drawer": drawer or {}, "evidence": f"tape: {why_t}; drawer: {why_d}"}
    return {"route": "found", "tape": tape, "drawer": drawer,
            "evidence": f"tape at ({tape['center'][0]:.3f},{tape['center'][1]:.3f}) od {tape['od']*1000:.0f} mm; "
                        f"drawer front x {drawer['x_front']:.3f}, housing x {drawer['x_housing']:.3f}, y {drawer['y_center']:.3f}"}
