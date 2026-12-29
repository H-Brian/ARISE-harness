"""Find the J hook on the board's top strip from one close wrist-camera RGB-D frame (vision only).

The strip's front face is the dominant vertical plane facing the robots near the expected hook
height; the hook is the connected set of depth points standing 3-50 mm proud of that face. From
those points: the stem (upper part, close to the face), the J bottom (lowest points), the tip
(the most proud points) and the top of the tip. All distances are measured along the face's
outward normal, so they hold whatever the board's yaw.
"""
import os
import sys
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import camera, fit_plane, world_points  # noqa: E402


class Output(TypedDict):
    status: str
    hook: dict
    reason: str


def analyze(observation: Any, camera_name: str = "left_wrist", nominal=(0.45, -0.285, 0.27),
            search_xy: float = 0.07) -> dict:
    cam = camera(observation, camera_name)
    if cam is None:
        return {"status": "not_found", "reason": f"no camera {camera_name}"}
    W, V = world_points(cam)
    nx, ny, nz = nominal
    roi = V & (np.abs(W[..., 0] - nx) < 0.08) & (np.abs(W[..., 1] - ny) < search_xy) \
        & (W[..., 2] > nz - 0.12) & (W[..., 2] < nz + 0.06)
    P = W[roi]
    if len(P) < 300:
        return {"status": "not_found", "reason": f"only {len(P)} points near the hook"}
    fit = fit_plane(P[::3], (-1.0, 0.0, 0.0), tol=0.0015, min_cos=0.95)
    if fit is None:
        return {"status": "not_found", "reason": "no strip face"}
    p0, n = fit                       # n points out of the face, toward the robots
    D = np.where(V, (W - p0) @ n, -1.0)
    m = roi & (D > 0.0025) & (D < 0.05)
    m = ndi.binary_opening(m, iterations=1)
    lab, k = ndi.label(m)
    if k == 0:
        return {"status": "not_found", "reason": "nothing proud of the strip face"}
    best, bscore = None, -1e9
    for j in range(1, k + 1):
        mm = lab == j
        cnt = int(mm.sum())
        if cnt < 40:
            continue
        q = W[mm]
        ext = np.ptp(q, axis=0)
        if ext[2] < 0.02 or ext[2] > 0.11 or np.ptp(q[:, 1]) > 0.03:
            continue
        score = cnt - 3000 * abs(float(np.median(q[:, 1])) - ny)
        if score > bscore:
            best, bscore = mm, score
    if best is None:
        return {"status": "not_found", "reason": "no hook-shaped protrusion"}
    q = W[best]
    d = D[best]
    hy = float(np.median(q[:, 1]))
    zmin = float(np.percentile(q[:, 2], 1))
    zmax = float(np.percentile(q[:, 2], 99))
    tip_d = float(np.percentile(d, 99))
    # stem = points well above the J bottom
    upper = q[:, 2] > zmin + 0.03
    stem_front_d = float(np.percentile(d[upper], 90)) if upper.sum() > 10 else float(np.percentile(d, 30))
    tube_w = float(np.percentile(q[upper, 1], 95) - np.percentile(q[upper, 1], 5)) if upper.sum() > 10 else 0.007
    tipz = q[d > tip_d - 0.006][:, 2]
    tip_top = float(np.percentile(tipz, 97)) if len(tipz) else zmin + 0.015
    # point on the face below the hook stem at y=hy
    face_pt = p0 + n * (-(0.0))
    return {"status": "found", "reason": "",
            "hook": {"y": hy, "z_bottom": zmin, "z_top_seen": zmax, "tip_d": tip_d,
                     "stem_front_d": stem_front_d, "tip_top_z": tip_top, "tube_w": tube_w,
                     "face_p0": [float(v) for v in face_pt], "face_n": [float(v) for v in n],
                     "n_points": int(best.sum())}}


def run(ctx: NodeContext, observation: Any = None, camera_name: str = "left_wrist",
        nominal: Any = (0.45, -0.285, 0.27)) -> Output:
    if observation is None:
        observation = ctx.tool("robot.get_observation")
    out = analyze(observation, camera_name, tuple(nominal))
    if out.get("status") != "found":
        raise RuntimeError(f"hook not found: {out.get('reason')}")
    return {"status": out.get("status", "not_found"), "hook": out.get("hook", {}), "reason": out.get("reason", "")}
