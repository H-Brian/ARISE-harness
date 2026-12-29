"""Combine the basket found by perceive_by_height (largest raised blob in the scene
camera's depth) with the chocolate pudding: the only low, flat-topped box on the table
(upward-facing depth surface 12-45 mm above the table), found in both cameras."""
import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

"""Shared camera geometry helpers (pure numpy; no simulator access)."""
import numpy as np
from scipy.ndimage import binary_opening, label, uniform_filter
from scipy.spatial.transform import Rotation


def cam_by_name(cameras, name):
    if isinstance(cameras, dict):
        cameras = list(cameras.values())
    for c in cameras:
        if c.get("name") == name:
            return c
    return None


def pose_rt(pose):
    r, p = pose["rotation"], pose["position"]
    R = Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix()
    return R, np.array([p["x"], p["y"], p["z"]], dtype=np.float64)


def world_points(cam):
    """Per-pixel world points (H,W,3) and validity mask from a calibrated RGB-D frame."""
    dep = np.asarray(cam["depth"], dtype=np.float64)
    K = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = dep.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(dep) & (dep > 0.02) & (dep < 3.0)
    z = np.where(valid, dep, 0.0)
    pc = np.stack([(us - K[0, 2]) * z / K[0, 0], (vs - K[1, 2]) * z / K[1, 1], z], axis=-1)
    R, t = pose_rt(cam["pose"])
    return pc @ R.T + t, valid


def up_normal_z(P):
    dx = np.gradient(P, axis=1)
    dy = np.gradient(P, axis=0)
    n = np.cross(dx, dy)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    return uniform_filter(np.abs(n[..., 2]), 3)


def flat_top_blobs(cam, surface_z=0.0, h_lo=0.012, h_hi=0.045, nz_min=0.9, min_px=15,
                   exclude_xy=None):
    """Connected blobs of upward-facing surface pixels that sit h_lo..h_hi above the table.

    exclude_xy: list of (cx, cy, half_x, half_y) world rectangles to ignore (e.g. the basket).
    """
    P, valid = world_points(cam)
    H = P[..., 2] - surface_z
    m = valid & (H > h_lo) & (H < h_hi) & (up_normal_z(P) > nz_min)
    if exclude_xy:
        for (cx, cy, hx, hy) in exclude_xy:
            m &= ~((np.abs(P[..., 0] - cx) < hx) & (np.abs(P[..., 1] - cy) < hy))
    m = binary_opening(m, iterations=1)
    lab, n = label(m)
    rgb = np.asarray(cam["rgb"])
    out = []
    for i in range(1, n + 1):
        s = lab == i
        if int(s.sum()) < min_px:
            continue
        pts = P[s]
        out.append({"n": int(s.sum()), "pts": pts, "mask": s,
                    "xy": pts[:, :2].mean(0), "top": float(np.median(pts[:, 2])),
                    "rgb": rgb[s].reshape(-1, 3).mean(0)})
    return out


def footprint(pts_xy):
    """PCA footprint: centre (mid of 2-98% extents), long axis unit vector, length, width."""
    c = pts_xy.mean(0)
    cov = np.cov((pts_xy - c).T)
    ev, evec = np.linalg.eigh(cov)
    major = evec[:, 1]
    minor = np.array([-major[1], major[0]])
    a = (pts_xy - c) @ major
    b = (pts_xy - c) @ minor
    a_lo, a_hi = np.percentile(a, [1, 99])
    b_lo, b_hi = np.percentile(b, [1, 99])
    centre = c + major * 0.5 * (a_lo + a_hi) + minor * 0.5 * (b_lo + b_hi)
    return centre, major, float(a_hi - a_lo), float(b_hi - b_lo)


def v3(a):
    return {"x": float(a[0]), "y": float(a[1]), "z": float(a[2])}


log = logging.getLogger(__name__)


class Output(TypedDict):
    found: bool
    basket_obb: dict
    basket_center: dict
    basket_top_z: float
    pudding_xy: dict
    pudding_top_z: float
    pudding_axis_deg: float
    evidence: str


def _basket(basket):
    if not basket or basket.get("route") != "found":
        raise RuntimeError(f"NOT_FOUND: basket: {basket.get('evidence') if basket else 'no result'}")
    obb = basket["obb"]
    c = np.array([obb["center"]["x"], obb["center"]["y"]])
    L, W = float(basket["length_m"]), float(basket["width_m"])
    top = float(basket["height_m"])
    if max(L, W) < 0.11 or top < 0.08:
        raise RuntimeError(f"NOT_FOUND: largest raised blob is {L*1000:.0f}x{W*1000:.0f}x{top*1000:.0f} mm, not basket-sized")
    half = np.array([0.5 * max(L, W), 0.5 * max(L, W)])
    return {"center": c, "half": half, "top": top, "obb": obb, "n": len(basket.get("candidates") or [])}


def run(ctx: NodeContext, cameras: Any, basket: Any) -> Output:
    agent = cam_by_name(cameras, "agentview")
    wrist = cam_by_name(cameras, "robot0_eye_in_hand")
    bk = _basket(basket)
    excl = [(bk["center"][0], bk["center"][1], bk["half"][0] + 0.03, bk["half"][1] + 0.03)]
    blobs = []
    for cam in (agent, wrist):
        if cam is None:
            continue
        for bl in flat_top_blobs(cam, exclude_xy=excl):
            bl["cam"] = cam["name"]
            blobs.append(bl)
    if not blobs:
        raise RuntimeError("NOT_FOUND: no low flat-topped object on the table in either camera")
    # Group blobs from different cameras that belong to the same object (within 6 cm).
    best = max(blobs, key=lambda b: b["n"])
    group = [b for b in blobs if np.linalg.norm(b["xy"] - best["xy"]) < 0.06]
    pts = np.concatenate([b["pts"] for b in group], axis=0)
    centre, major, length, width = footprint(pts[:, :2])
    top = float(np.median(pts[:, 2]))
    axis_deg = float(np.degrees(np.arctan2(major[1], major[0])))
    ev = (f"basket c=({bk['center'][0]:.3f},{bk['center'][1]:.3f}) half=({bk['half'][0]:.3f},{bk['half'][1]:.3f}) "
          f"top={bk['top']:.3f}; pudding c=({centre[0]:.3f},{centre[1]:.3f}) "
          f"{length*1000:.0f}x{width*1000:.0f}mm top={top:.3f} axis={axis_deg:.0f}deg from "
          f"{[(b['cam'], b['n']) for b in group]}; {len(blobs)} flat blobs")
    log.info("scene", extra={"data": {"evidence": ev}})
    obb = bk["obb"]
    return {"found": True, "basket_obb": obb,
            "basket_center": v3([bk["center"][0], bk["center"][1], bk["top"]]),
            "basket_top_z": bk["top"],
            "pudding_xy": v3([centre[0], centre[1], top]), "pudding_top_z": top,
            "pudding_axis_deg": axis_deg, "evidence": ev}
