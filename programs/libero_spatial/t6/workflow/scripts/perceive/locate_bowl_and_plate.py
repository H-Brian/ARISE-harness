"""Vision-only localisation of the black bowl next to the cookie box and of the plate.

Uses the agentview RGB-D frame only: metric depth is back-projected with the camera
intrinsics/pose into the robot-base frame, the table plane height is the dominant depth
height, and objects are blobs standing above it:
  * bowls      -> connected blobs in the rim band (3.2-7.5 cm above the table) with a
                  ~10 cm round footprint; centre = midrange of the rim ring
  * plate      -> a flat (<3 cm), wide (9-26 cm), bright blob
  * cookie box -> a low (1.4-3 cm) compact blob that is neither a bowl nor the plate
The bowl "next to the cookie box" is the bowl candidate closest to a cookie-box blob.
"""
import logging
from gap import NodeContext
from gap_core.types import Quaternion, Vec3
import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


def _backproject(depth, K, pose):
    q = pose["rotation"]; p = pose["position"]
    R = Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()
    t = np.array([p["x"], p["y"], p["z"]])
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    cam = np.stack([(us - K[0, 2]) * depth / K[0, 0], (vs - K[1, 2]) * depth / K[1, 1], depth], -1)
    return cam @ R.T + t


def _table_height(z):
    sel = z[(z > -0.15) & (z < 0.15)]
    hist, edges = np.histogram(sel, bins=300, range=(-0.15, 0.15))
    i = int(hist.argmax())
    return float(0.5 * (edges[i] + edges[i + 1]))


def _blobs(mask, P, hgt, min_px=60):
    lab, n = ndimage.label(mask)
    out = []
    for i in range(1, n + 1):
        m = lab == i
        if m.sum() < min_px:
            continue
        pts = P[m]
        lo = np.percentile(pts[:, :2], 2, 0); hi = np.percentile(pts[:, :2], 98, 0)
        out.append(dict(n=int(m.sum()), mask=m, ext=hi - lo, mid=0.5 * (lo + hi),
                        hmax=float(np.percentile(hgt[m], 98))))
    return out


def run(ctx: NodeContext):
    obs = ctx.tool("robot.get_observation")
    cams = obs["cameras"]
    if isinstance(cams, dict):
        cams = list(cams.values())
    cam = next(c for c in cams if c["name"] == "agentview")
    depth = np.asarray(cam["depth"], dtype=np.float64)
    rgb = np.asarray(cam["rgb"])
    P = _backproject(depth, np.asarray(cam["intrinsics"], dtype=np.float64), cam["pose"])
    tz = _table_height(P[..., 2])
    hgt = P[..., 2] - tz
    work = (P[..., 0] > 0.25) & (P[..., 0] < 1.1) & (np.abs(P[..., 1]) < 0.5) & np.isfinite(depth)

    rim = work & (hgt > 0.032) & (hgt < 0.075)
    bowls = [b for b in _blobs(rim, P, hgt)
             if 0.088 < b["ext"].min() and b["ext"].max() < 0.13 and b["hmax"] < 0.07]
    low = work & (hgt > 0.004) & (hgt < 0.03)
    bright = rgb.astype(float).mean(-1)
    plates = [b for b in _blobs(low, P, hgt)
              if 0.09 < b["ext"].min() and b["ext"].max() < 0.26 and bright[b["mask"]].mean() > 120]
    excl = np.zeros_like(low)
    xy = P[..., :2]
    for b in bowls:
        excl |= np.linalg.norm(xy - b["mid"], axis=-1) < 0.065
    for p in plates:
        excl |= p["mask"]
    boxes = [b for b in _blobs(low & ~excl, P, hgt)
             if 0.04 < b["ext"].max() < 0.11 and 0.03 < b["ext"].min() and 0.012 < b["hmax"] < 0.03]

    diag = {"table_z": tz, "n_bowls": len(bowls), "n_plates": len(plates), "n_boxes": len(boxes),
            "bowls": [[float(v) for v in b["mid"]] + [b["hmax"]] for b in bowls],
            "plates": [[float(v) for v in p["mid"]] for p in plates],
            "boxes": [[float(v) for v in b["mid"]] for b in boxes]}
    log.info("perception", extra={"data": diag})
    if not bowls or not plates:
        return {"exit": "not_found", "diag": diag}

    def cookie_dist(b):
        if not boxes:
            return 1.0
        return min(float(np.linalg.norm(b["mid"] - c["mid"])) for c in boxes)
    # Fingertip drop below the reported TCP, measured from the wrist camera: the open
    # fingers are the only surfaces closer than 15 cm to it; their lowest points are the tips.
    wcam = next(c for c in cams if c["name"] == "robot0_eye_in_hand")
    wd = np.asarray(wcam["depth"], dtype=np.float64)
    WP = _backproject(wd, np.asarray(wcam["intrinsics"], dtype=np.float64), wcam["pose"])
    near = np.isfinite(wd) & (wd > 0) & (wd < 0.15)
    ee_z = float(obs["arms"][0]["ee_pose"]["position"]["z"])
    finger_drop = float(ee_z - np.percentile(WP[near][:, 2], 1)) if near.sum() > 200 else 0.11
    diag["finger_drop"] = finger_drop
    log.info("finger", extra={"data": {"finger_drop": finger_drop, "near_px": int(near.sum())}})
    bowl = min(bowls, key=lambda b: (round(cookie_dist(b), 2), b["hmax"]))
    plate = max(plates, key=lambda p: p["n"])
    return {
        "exit": "found",
        "bowl": {"x": float(bowl["mid"][0]), "y": float(bowl["mid"][1]), "z": float(tz + bowl["hmax"])},
        "plate": {"x": float(plate["mid"][0]), "y": float(plate["mid"][1]), "z": float(tz + plate["hmax"])},
        "table_z": tz,
        "finger_drop": finger_drop,
        "diag": diag,
    }
