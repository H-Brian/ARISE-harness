"""Locate the bowl and the plate from the fixed agentview RGB-D frame.

Adapted from perceiving-objects-by-height (no VLM available): every agentview depth
pixel is back-projected to the connector-world frame, the table plane is the dominant
height mode in the work area, and objects are connected blobs in a height band above it.
The bowl is the blob 25-75 mm tall nearest the bowl search area; its centre comes from a
circle fit to its rim (top band), which the oblique camera sees all around. The plate is
the 3-30 mm blob nearest the plate search area, with the bowl's disc masked out; its
centre is the middle of its robust XY extent.
"""
from typing import Any
import logging
import numpy as np
from gap import NodeContext
from typing import TypedDict as _TD


class Output(_TD, total=False):
    pass

from scipy.ndimage import label, binary_opening
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


def _cam(cameras, name):
    for c in cameras:
        if c.get("name") == name:
            return c
    return None


def _world(frame):
    depth = np.asarray(frame["depth"], dtype=np.float64)
    if depth.ndim == 3:
        depth = depth[..., 0]
    k = np.asarray(frame["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0)
    z = np.where(valid, depth, 0.0)
    cam = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], axis=-1)
    r, p = frame["pose"]["rotation"], frame["pose"]["position"]
    R = Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix()
    return cam @ R.T + np.array([p["x"], p["y"], p["z"]]), valid


def _circle(xy):
    A = np.column_stack([2 * xy[:, 0], 2 * xy[:, 1], np.ones(len(xy))])
    b = (xy ** 2).sum(1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy, c = sol
    return np.array([cx, cy]), float(np.sqrt(max(c + cx * cx + cy * cy, 0.0)))


def _ransac_circle(xy, r_lo, r_hi, tol, iters=400, seed=0):
    """Deterministic RANSAC circle: most points within `tol` of a circle whose radius is in [r_lo, r_hi]."""
    rng = np.random.default_rng(seed)
    best, best_n = None, 0
    n = len(xy)
    if n < 10:
        return None, 0
    for _ in range(iters):
        i = rng.choice(n, 3, replace=False)
        try:
            c, r = _circle(xy[i])
        except Exception:
            continue
        if not (r_lo <= r <= r_hi):
            continue
        d = np.abs(np.hypot(xy[:, 0] - c[0], xy[:, 1] - c[1]) - r)
        k = int((d < tol).sum())
        if k > best_n:
            best, best_n = (c, r), k
    if best is None:
        return None, 0
    c, r = best
    for _ in range(3):
        inl = np.abs(np.hypot(xy[:, 0] - c[0], xy[:, 1] - c[1]) - r) < tol
        c2, r2 = _circle(xy[inl])
        if not (r_lo - 0.004 <= r2 <= r_hi + 0.004):
            break
        c, r = c2, r2
    return (c, r), best_n


def _v(x, y, z):
    return {"x": float(x), "y": float(y), "z": float(z)}


def _blobs(mask, W, min_px):
    lab, n = label(mask, structure=np.ones((3, 3), bool))
    out = []
    for i in range(1, n + 1):
        m = lab == i
        if m.sum() >= min_px:
            out.append(m)
    return out


def run(ctx: NodeContext, cameras: Any = None, camera_name: str = "agentview",
        bowl_prior: Any = (0.57, 0.0), plate_prior: Any = (0.71, -0.02),
        search_radius_m: float = 0.12, rim_band_m: Any = (0.034, 0.06)) -> Output:
    frame = _cam(cameras or [], camera_name)
    if frame is None:
        raise RuntimeError(f"no camera {camera_name}")
    W, valid = _world(frame)
    area = valid & (W[..., 0] > 0.3) & (W[..., 0] < 0.95) & (np.abs(W[..., 1]) < 0.35)
    z = W[..., 2][area]
    hist, edges = np.histogram(z, bins=300, range=(-0.15, 0.15))
    i = int(hist.argmax())
    seed = 0.5 * (edges[i] + edges[i + 1])
    table_z = float(np.median(z[np.abs(z - seed) < 0.003]))
    H = np.where(valid, W[..., 2] - table_z, np.nan)
    bp = np.asarray(bowl_prior, float)
    pp = np.asarray(plate_prior, float)
    dist_b = np.hypot(W[..., 0] - bp[0], W[..., 1] - bp[1])
    dist_p = np.hypot(W[..., 0] - pp[0], W[..., 1] - pp[1])

    # ---- bowl ----
    # Rim band: the bowl is ~52 mm tall; its upper wall (inner and outer faces) lies on a circle of
    # radius ~40-56 mm. A radius-constrained RANSAC circle on that band ignores anything else at the
    # same height (the wine bottle that can touch the bowl in the image, the cream cheese box).
    roi = area & (dist_b < search_radius_m)
    band = roi & (H > rim_band_m[0]) & (H < rim_band_m[1])
    xy = W[band][:, :2]
    fit, n_in = _ransac_circle(xy, 0.040, 0.056, 0.004)
    if fit is None or n_in < 60:
        raise RuntimeError(f"bowl not found: no 40-56 mm rim circle in the {rim_band_m} m band near the bowl area "
                           f"({len(xy)} band points, best {n_in} inliers)")
    centre, radius = fit
    fit_ok = True
    rim_pts = W[band][np.abs(np.hypot(xy[:, 0] - centre[0], xy[:, 1] - centre[1]) - radius) < 0.004]
    top = float(np.percentile(rim_pts[:, 2] - table_z, 98))
    m = band
    # ---- plate ----
    pmask = area & (H > 0.003) & (H < 0.03) & (dist_p < search_radius_m + 0.02)
    pmask &= np.hypot(W[..., 0] - centre[0], W[..., 1] - centre[1]) > radius + 0.012
    pmask = binary_opening(pmask, iterations=1)
    pc = []
    for mm in _blobs(pmask, W, 200):
        pts2 = W[mm]
        ext = np.percentile(pts2[:, :2], 99, axis=0) - np.percentile(pts2[:, :2], 1, axis=0)
        if ext.max() > 0.2 or ext.min() < 0.06:
            continue
        c = pts2[:, :2].mean(0)
        pc.append((float(np.hypot(*(c - pp))), mm))
    if not pc:
        raise RuntimeError("plate not found: no 3-30 mm blob of plate size near the plate search area")
    pc.sort(key=lambda t: t[0])
    pm = pc[0][1]
    ppts = W[pm]
    lo, hi = np.percentile(ppts[:, :2], 1, axis=0), np.percentile(ppts[:, :2], 99, axis=0)
    pcen = 0.5 * (lo + hi)
    p_top = float(np.percentile(H[pm], 95))
    p_floor = float(np.percentile(H[pm], 20))
    out = {
        "route": "found",
        "table_z": table_z,
        "bowl_center": _v(centre[0], centre[1], table_z),
        "bowl_radius": float(radius),
        "bowl_top_z": table_z + top,
        "bowl_fit_ok": bool(fit_ok),
        "plate_center": _v(pcen[0], pcen[1], table_z),
        "plate_radius": float(0.25 * ((hi - lo).sum())),
        "plate_top_z": table_z + p_top,
        "plate_floor_z": table_z + p_floor,
        "n_bowl_px": int(n_in), "n_plate_px": int(pm.sum()),
    }
    log.info("located", extra={"data": {k: v for k, v in out.items()}})
    return out
