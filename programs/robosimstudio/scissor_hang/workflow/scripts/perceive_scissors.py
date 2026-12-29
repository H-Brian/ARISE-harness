"""Find the scissors lying on the mat in one wrist-camera RGB-D frame (vision only).

Depth pixels standing above a locally fitted support plane form the scissors blob. Its long
axis (PCA of the footprint) runs blade tip -> handles; the end where the footprint is wide is
the handle end. The enclosed non-scissors regions are the handle loops. The grasp is a
top-down pinch across the blades just below the hinge, with the TCP x axis pointing toward
the handles (so after pitching up the handles stand above the hand).
"""
import os
import sys
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import camera, fit_plane, frame_from_axes, pose, world_points  # noqa: E402


class Output(TypedDict):
    status: str
    grasp_pose: dict
    hinge: list
    axis: list
    length_m: float
    table_z: float
    loops: list
    loop: dict
    thickness_m: float
    blade_width_m: float
    reason: str
    up: list
    info: dict


def analyze(observation: Any, camera_name: str = "left_wrist", roi_center=(0.29, -0.27),
            roi_half=(0.16, 0.13), x_max: float = 0.43, min_h: float = 0.0032,
            grasp_frac: float = 0.33, grasp_h: float = 0.011) -> dict:
    cam = camera(observation, camera_name)
    if cam is None:
        return {"status": "not_found", "reason": f"no camera {camera_name}"}
    W, V = world_points(cam)
    cx, cy = roi_center
    roi = V & (np.abs(W[..., 0] - cx) < roi_half[0]) & (np.abs(W[..., 1] - cy) < roi_half[1]) \
        & (W[..., 0] < x_max) & (W[..., 2] < 0.05) & (W[..., 2] > -0.05)
    P = W[roi]
    if len(P) < 500:
        return {"status": "not_found", "reason": f"only {len(P)} depth points in ROI"}
    fit = fit_plane(P[::5], (0, 0, 1), tol=0.0015)
    if fit is None:
        return {"status": "not_found", "reason": "no support plane"}
    p0, n = fit
    H = np.where(V, (W - p0) @ n, -1.0)
    m = roi & (H > min_h) & (H < 0.04)
    m = ndi.binary_opening(m, iterations=1)
    lab, k = ndi.label(m)
    if k == 0:
        return {"status": "not_found", "reason": "nothing above the mat"}
    sz = ndi.sum(m, lab, range(1, k + 1))
    blob = lab == (int(np.argmax(sz)) + 1)
    Q = W[blob]
    if len(Q) < 800:
        return {"status": "not_found", "reason": f"largest blob only {len(Q)} px"}
    xy = Q[:, :2]
    c0 = xy.mean(0)
    _, _, vt = np.linalg.svd(xy - c0, full_matrices=False)
    ax = vt[0]
    lat = np.array([-ax[1], ax[0]])
    t = (xy - c0) @ ax
    w = (xy - c0) @ lat
    # handle end is the wide end: compare footprint width in the outer 25% of each end
    L = float(t.max() - t.min())
    lo = t < t.min() + 0.25 * L
    hi = t > t.max() - 0.25 * L
    wlo = float(np.ptp(w[lo])) if lo.any() else 0.0
    whi = float(np.ptp(w[hi])) if hi.any() else 0.0
    if wlo > whi:
        ax, lat, t, w = -ax, -lat, -t, -w
    tmin = float(t.min())
    hgt = H[blob]
    # grasp station on the blades just below the hinge
    tg = tmin + grasp_frac * L
    band = np.abs(t - tg) < 0.004
    gw = float(np.ptp(w[band])) if band.sum() > 5 else 0.02
    gl = float(np.median(w[band])) if band.sum() > 5 else 0.0
    gxy = c0 + ax * tg + lat * gl
    gpt = np.array([gxy[0], gxy[1], 0.0])
    # project onto plane: z where plane passes under gxy
    gpt[2] = p0[2] - (n[0] * (gxy[0] - p0[0]) + n[1] * (gxy[1] - p0[1])) / n[2]
    table_z = float(gpt[2])
    ax3 = np.array([ax[0], ax[1], 0.0])
    G = frame_from_axes(-ax3, -n, gpt + n * grasp_h)   # x_tcp toward the blade tip
    # loops: enclosed holes in the blob
    filled = ndi.binary_fill_holes(blob)
    holes = filled & ~blob
    hl, hn = ndi.label(holes)
    thick = float(np.percentile(hgt[t > tmin + 0.75 * L], 90)) if (t > tmin + 0.75 * L).any() else 0.01
    loops = []
    for j in range(1, hn + 1):
        hm = (hl == j) & V
        if hm.sum() < 60:
            continue
        hp = W[hm][:, :2]
        ht = (hp - c0) @ ax
        hw = (hp - c0) @ lat
        tc, wc = float(np.median(ht)), float(np.median(hw))
        if abs(wc) < 0.008:          # the slot between the two shanks, not a finger loop
            continue
        cxy = c0 + ax * tc + lat * wc
        cz = p0[2] - (n[0] * (cxy[0] - p0[0]) + n[1] * (cxy[1] - p0[1])) / n[2] + 0.5 * thick
        loops.append({"center": [float(cxy[0]), float(cxy[1]), float(cz)],
                      "t_from_tip": tc - tmin, "lat": wc,
                      "len_m": float(np.percentile(ht, 97) - np.percentile(ht, 3)),
                      "wid_m": float(np.percentile(hw, 97) - np.percentile(hw, 3)),
                      "px": int(hm.sum())})
    if not loops:
        return {"status": "not_found", "reason": "no handle loop found"}
    loops.sort(key=lambda d: -d["px"])
    return {"status": "found", "grasp_pose": pose(G), "up": [float(v) for v in n], "hinge": [float(v) for v in gpt],
            "axis": [float(ax[0]), float(ax[1]), 0.0], "length_m": L, "table_z": table_z,
            "loops": loops, "loop": loops[0], "thickness_m": thick, "blade_width_m": gw,
            "reason": ""}


def run(ctx: NodeContext, observation: Any = None, camera_name: str = "left_wrist",
        grasp_frac: float = 0.33, grasp_h: float = 0.011) -> Output:
    if observation is None:
        observation = ctx.tool("robot.get_observation")
    out = analyze(observation, camera_name, grasp_frac=grasp_frac, grasp_h=grasp_h)
    if out.get("status") != "found":
        raise RuntimeError(f"scissors not found: {out.get('reason')}")
    base = {"up": [0.0, 0.0, 1.0], "status": "not_found", "grasp_pose": {}, "hinge": [], "axis": [], "length_m": 0.0,
            "table_z": 0.0, "loops": [], "loop": {}, "thickness_m": 0.0, "blade_width_m": 0.0, "reason": ""}
    base.update(out)
    base["info"] = {k: out[k] for k in ("grasp_pose", "hinge", "axis", "length_m", "table_z", "loop", "loops",
                                       "thickness_m", "blade_width_m", "up")}
    return base
