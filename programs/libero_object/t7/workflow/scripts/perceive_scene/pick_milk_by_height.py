"""Localize the milk carton (and pass through the basket) from the agentview RGB-D frame.

Adapted from the `perceiving-objects-by-height` canonical script: every valid
depth pixel gets its height above a fitted floor plane, pixels in a height
band become 8-connected blobs, and each blob is described by its world-frame
extent. Two blobs are chosen by geometry + appearance (no detector / VLM is
available in this installation):

* basket - the blob with the largest footprint (12-24 cm on a side,
  10-18 cm tall): a wide, open container.
* milk  - among carton-sized blobs (footprint <= 9 cm, 10-17 cm tall) the one
  whose pixels are least saturated (white/grey carton print) - the orange
  juice carton of the same shape is strongly saturated orange/yellow.

The carton centre is taken from its visible faces: lateral (y) from the
2-98 % extent mid-point; depth (x) from the face nearest the camera pushed
back by half the measured lateral width (the carton is square in plan).
"""

from __future__ import annotations

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.ndimage import binary_opening, label
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    milk_center: dict
    milk_top_z: float
    milk_width_m: float
    milk_obb: dict
    basket_center: dict
    basket_rim_z: float
    basket_size: dict
    basket_obb: dict
    candidates: list
    evidence: str


def _pose_matrix(pose: dict[str, Any]) -> np.ndarray:
    rot, pos = pose["rotation"], pose["position"]
    mat = np.eye(4)
    mat[:3, :3] = Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]]).as_matrix()
    mat[:3, 3] = [pos["x"], pos["y"], pos["z"]]
    return mat


def _pixel_points(frame: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    depth = np.asarray(frame["depth"], dtype=np.float64)
    k = np.asarray(frame["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0) & (depth < 5.0)
    z = np.where(valid, depth, 0.0)
    cam = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], axis=-1)
    m = _pose_matrix(frame["pose"])
    return cam @ m[:3, :3].T + m[:3, 3], valid


def _fit_plane(points: np.ndarray, inlier_m: float = 0.004):
    """RANSAC-free floor fit: lowest dense z-level, refined by least squares."""
    if len(points) < 100:
        return None
    z = points[:, 2]
    hist, edges = np.histogram(z, bins=200, range=(np.percentile(z, 1) - 0.01, np.percentile(z, 60)))
    z0 = 0.5 * (edges[np.argmax(hist)] + edges[np.argmax(hist) + 1])
    sel = np.abs(z - z0) < inlier_m * 3
    p = points[sel]
    if len(p) < 50:
        return None
    a = np.c_[p[:, 0], p[:, 1], np.ones(len(p))]
    coef, *_ = np.linalg.lstsq(a, p[:, 2], rcond=None)
    n = np.array([-coef[0], -coef[1], 1.0])
    n /= np.linalg.norm(n)
    p0 = np.array([0.0, 0.0, coef[2]])
    return p0, n


def _v3(a) -> dict:
    return {"x": float(a[0]), "y": float(a[1]), "z": float(a[2])}


def _obb(center, half) -> dict:
    return {"center": _v3(center), "extent": _v3(half),
            "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0}}


def run(
    ctx: NodeContext,
    cameras: Any = None,
    basket_route: str = "found",
    basket_obb: Any = None,
    camera_name: str = "agentview",
    min_height_m: float = 0.012,
    max_height_m: float = 0.25,
    min_points: int = 300,
    exclude_base_radius_m: float = 0.25,
) -> Output:
    cams = cameras or []
    if isinstance(cams, dict):
        cams = list(cams.values())
    cam = next((c for c in cams if c.get("name") == camera_name), None)
    if cam is None:
        raise RuntimeError(f"NOT_FOUND: no camera frame named {camera_name!r}")
    world, valid = _pixel_points(cam)
    fit = _fit_plane(world[valid][::4])
    if fit is None:
        raise RuntimeError("NOT_FOUND: could not fit the floor plane")
    p0, n = fit
    height = np.where(valid, (world - p0) @ n, np.nan)
    mask = valid & (height >= min_height_m) & (height <= max_height_m)
    mask = binary_opening(mask, iterations=1)
    labels, n_lab = label(mask, structure=np.ones((3, 3), dtype=bool))
    rgb = np.asarray(cam["rgb"], dtype=np.float64) / 255.0

    cands = []
    for lab in range(1, n_lab + 1):
        m = labels == lab
        npx = int(m.sum())
        if npx < min_points:
            continue
        pts = world[m]
        hh = height[m]
        lo = np.percentile(pts, 2, axis=0)
        hi = np.percentile(pts, 98, axis=0)
        c = rgb[m]
        mx, mn = c.max(1), c.min(1)
        sat = (mx - mn) / np.maximum(mx, 1e-6)
        cands.append({
            "label": lab, "n": npx, "lo": lo, "hi": hi,
            "ext_x": float(hi[0] - lo[0]), "ext_y": float(hi[1] - lo[1]),
            "top": float(np.percentile(hh, 99)),
            "sat": float(np.median(sat)),
            "pts": pts, "h": hh,
        })
    summary = [{"n": c["n"], "ext_x": round(c["ext_x"], 3), "ext_y": round(c["ext_y"], 3),
                "top": round(c["top"], 3), "sat": round(c["sat"], 3),
                "mid": [round(float(v), 3) for v in (c["lo"] + c["hi"]) / 2]} for c in cands]
    logger.info("height blobs", extra={"data": {"candidates": summary}})

    # the arm's own pedestal stands at the robot base (connector origin): never a target
    cands_all = cands
    cands = [c for c in cands if float(np.hypot(*((c["lo"][:2] + c["hi"][:2]) / 2))) > float(exclude_base_radius_m)]
    baskets = [c for c in cands if 0.12 <= max(c["ext_x"], c["ext_y"]) <= 0.26
               and min(c["ext_x"], c["ext_y"]) >= 0.10 and 0.10 <= c["top"] <= 0.19]
    cartons = [c for c in cands if max(c["ext_x"], c["ext_y"]) <= 0.10 and 0.10 <= c["top"] <= 0.17
               and 0.15 <= c["sat"] <= 0.65]
    if basket_route != "found" or not basket_obb:
        raise RuntimeError(f"NOT_FOUND: canonical height perception found no basket ({basket_route})")
    if not baskets:
        logger.warning("no basket-sized blob in the milk picker's own candidates")
    if not cartons:
        raise RuntimeError(f"NOT_FOUND: no carton-sized blob among {summary}")
    milk = min(cartons, key=lambda c: c["sat"])

    # basket: from the canonical perceive_by_height OBB (base on the floor, z half = height / 2)
    bc = basket_obb["center"]
    bext = basket_obb["extent"]
    bmid = np.array([bc["x"], bc["y"], bc["z"]])
    brim = float(bc["z"] + bext["z"])
    bsize = {"x": 2 * bext["x"], "y": 2 * bext["y"], "z": 2 * bext["z"]}

    # milk: lateral from extent mid-point; depth from the camera-facing face
    pts, hh = milk["pts"], milk["h"]
    body = pts[(hh > 0.02) & (hh < 0.09)]
    if len(body) < 50:
        body = pts
    y_lo, y_hi = np.percentile(body[:, 1], [2, 98])
    width = float(y_hi - y_lo)
    cam_pos = _pose_matrix(cam["pose"])[:3, 3]
    toward_cam_x = 1.0 if cam_pos[0] > float(np.median(body[:, 0])) else -1.0
    face_x = float(np.percentile(body[:, 0], 90 if toward_cam_x > 0 else 10))
    half_w = 0.5 * min(max(width, 0.04), 0.07)
    mx_ = face_x - toward_cam_x * half_w
    my_ = 0.5 * (y_lo + y_hi)
    mtop = float(p0[2] + milk["top"])
    mcen = np.array([mx_, my_, p0[2] + 0.5 * milk["top"]])
    out: Output = {
        "route": "found",
        "milk_center": _v3(mcen),
        "milk_top_z": mtop,
        "milk_width_m": width,
        "milk_obb": _obb(mcen, [half_w, half_w, 0.5 * milk["top"]]),
        "basket_center": _v3(bmid),
        "basket_rim_z": brim,
        "basket_size": bsize,
        "basket_obb": basket_obb,
        "candidates": summary,
        "evidence": (f"milk at ({mx_:.3f},{my_:.3f}) top {mtop:.3f} width {width:.3f} sat {milk['sat']:.2f}; "
                     f"basket at ({bmid[0]:.3f},{bmid[1]:.3f}) rim {brim:.3f}; floor z {p0[2]:.4f}"),
    }
    logger.info("perceived", extra={"data": {"evidence": out["evidence"]}})
    return out
