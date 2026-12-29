"""Locate the bowl in the open top drawer and the plate from the agentview RGB-D image.

Vision only: back-project the calibrated agentview depth into the robot-base frame,
then
  * bowl  = largest bright (patterned porcelain) blob whose points lie in the drawer
            height band (above the drawer floor, below the cabinet top) -- the second
            bowl stands on the cabinet top, above that band, and the cabinet is dark;
            centre = circle fit to its rim points (the highest 12 mm).
  * plate = red rim ring just above the table; centre = circle fit to the ring.
"""
import logging
from typing import TypedDict
import numpy as np
from scipy import ndimage
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    grasp_dir_deg: float
    clearance: float
    bowl_center: dict
    plate_center: dict
    bowl_rim_z: float
    bowl_radius: float
    plate_radius: float


def _quat_to_mat(q):
    x, y, z, w = q["x"], q["y"], q["z"], q["w"]
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _circle(xy):
    A = np.c_[2 * xy, np.ones(len(xy))]
    b = (xy ** 2).sum(1)
    s = np.linalg.lstsq(A, b, rcond=None)[0]
    return s[:2], float(np.sqrt(max(s[2] + s[:2] @ s[:2], 0.0)))


def run(ctx: NodeContext, band_lo: float = 0.155, band_hi: float = 0.212,
        rim_band: float = 0.012, dir_lo: int = 90, dir_hi: int = 215,
        dir_halfwidth: float = 12.0) -> Output:
    obs = ctx.tool("robot.get_observation")
    cam = next(c for c in obs["cameras"] if c["name"] == "agentview")
    rgb = np.asarray(cam["rgb"]).astype(float)
    d = np.asarray(cam["depth"], dtype=float)
    K = np.asarray(cam["intrinsics"], dtype=float)
    t = np.array([cam["pose"]["position"][k] for k in "xyz"], float)
    Rm = _quat_to_mat(cam["pose"]["rotation"])
    H, W = d.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    pc = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], -1)
    P = pc @ Rm.T + t
    br = rgb.mean(-1)

    # --- bowl in the drawer
    m = (br > 70) & (P[..., 2] > band_lo) & (P[..., 2] < band_hi) & (d > 0)
    lab, n = ndimage.label(m)
    if n == 0:
        raise RuntimeError("perceive: no bright blob in the drawer height band")
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    k = int(np.argmax(sizes)) + 1
    pts = P[lab == k]
    if len(pts) < 500:
        raise RuntimeError(f"perceive: bowl blob too small ({len(pts)} px)")
    zmax = float(np.percentile(pts[:, 2], 99.5))
    rim = pts[pts[:, 2] > zmax - rim_band]
    bc, br_ = _circle(rim[:, :2])
    # --- grasp direction: the rim azimuth with the most free room between the rim
    # and the nearest obstacle (drawer walls) at finger height, so the fully open
    # outer finger fits.  Searched over the wrist-friendly azimuth range.
    Pf = P.reshape(-1, 3)
    rel = Pf[:, :2] - bc
    rr = np.linalg.norm(rel, axis=1)
    az = np.degrees(np.arctan2(rel[:, 1], rel[:, 0]))
    obst = (rr > 0.058) & (rr < 0.16) & (Pf[:, 2] > zmax - 0.045)
    ro, ao = rr[obst], az[obst]
    best, best_c, table = None, -1.0, {}
    for a in range(dir_lo, dir_hi + 1, 5):
        da = np.abs((ao - a + 180) % 360 - 180)
        c = float(ro[da < dir_halfwidth].min()) if np.any(da < dir_halfwidth) else 0.16
        table[a] = round(c, 3)
        if c > best_c + 1e-6:
            best, best_c = a, c
    # prefer the centre of the widest plateau of near-best directions
    good = [a for a, c in table.items() if c >= best_c - 0.002]
    best = float(np.median(good)) if good else float(best)
    # --- plate: red rim ring just above the table
    red = ((rgb[..., 0] > 120) & (rgb[..., 0] - rgb[..., 1] > 50) & (rgb[..., 0] - rgb[..., 2] > 50)
           & (P[..., 2] < 0.015) & (P[..., 2] > -0.02))
    lab2, n2 = ndimage.label(red)
    if n2 == 0:
        raise RuntimeError("perceive: no red plate rim found")
    sizes2 = ndimage.sum(red, lab2, range(1, n2 + 1))
    k2 = int(np.argmax(sizes2)) + 1
    c0 = P[lab2 == k2][:, :2].mean(0)
    sel = red & (np.linalg.norm(P[..., :2] - c0, axis=-1) < 0.1)
    pc_, pr = _circle(P[sel][:, :2])
    out = {
        "grasp_dir_deg": best, "clearance": best_c,
        "bowl_center": {"x": float(bc[0]), "y": float(bc[1]), "z": zmax},
        "plate_center": {"x": float(pc_[0]), "y": float(pc_[1]), "z": float(np.percentile(P[sel][:, 2], 50))},
        "bowl_rim_z": zmax, "bowl_radius": br_, "plate_radius": pr,
    }
    log.info("perceived", extra={"data": {**out, "clear_table": table, "bowl_px": int(len(pts)), "plate_px": int(sel.sum())}})
    if not (0.035 < br_ < 0.07):
        raise RuntimeError(f"perceive: bowl rim radius {br_:.3f} implausible")
    return out
