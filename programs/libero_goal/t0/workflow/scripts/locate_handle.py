"""Place the middle-drawer handle on the cabinet face found by locate_fixture_face.

The handles are horizontal bars standing proud of the drawer fronts. From the same scene-camera depth, keep the
points 6-45 mm in front of the fitted face plane, rasterize them on the face (along-face x height, 5 mm cells),
and split them into connected blobs. A handle is a blob that is bar-shaped: 50-130 mm long along the face and
at most 30 mm tall. The cabinet has three drawers, so the middle drawer's handle is the middle of the stacked
bars (by height); with fewer bars seen, the one nearest the expected middle-handle height above the face's
bottom. The bar centre is the 2-98 percentile midpoint along the face, the proud surface minus half the bar's
thickness out of the face, and the blob's mid-height. Vision only.

The face normal is snapped to the commanded facing when within snap_deg: the face fit can be tilted by clutter
standing beside the cabinet, and this fixture always stands square to the robot.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from typing import Any, TypedDict
import logging
import numpy as np
from scipy import ndimage
from gap import NodeContext
from locate_fixture_face import _camera, world_points, _vec, _v3

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    handle: dict[str, float]
    face_normal: dict[str, float]
    handle_z_span: list[float]
    n_points: int
    bars: list[list[float]]
    evidence: str


def run(ctx: NodeContext, face_center: Any, face_normal: Any, face_bottom_z: float, face_top_z: float,
        camera_name: str = "agentview", facing: Any = (0.0, 1.0, 0.0), snap_deg: float = 25.0,
        out_range: Any = (0.006, 0.045), bar_half_thickness: float = 0.008, cell: float = 0.005,
        bar_len_range: Any = (0.05, 0.13), bar_max_height: float = 0.03, middle_height: float = 0.091,
        search_halfwidth: float = 0.25, work_volume: Any = None) -> Output:
    obs = ctx.tool("robot.get_observation")
    cam = _camera(obs, None, camera_name)
    P = world_points(cam)
    c = _vec(face_center)
    n = _vec(face_normal)
    f = _vec(facing)
    f = f / np.linalg.norm(f)
    snapped = False
    if np.degrees(np.arccos(np.clip(n @ f, -1, 1))) <= snap_deg:
        n, snapped = f.copy(), True
    # Re-seat the face plane along the (snapped) normal: within the work volume, the cabinet front is the
    # densest layer of points along the facing direction (a sharp histogram peak; the cabinet's side face and
    # the rack behind it spread evenly). The RANSAC fit can lock onto a plane behind the front when clutter
    # beside the cabinet outnumbers it, so the peak, not the fit, places the plane.
    up = np.array([0.0, 0.0, 1.0])
    r = np.cross(-n, up)
    r /= np.linalg.norm(r)
    if work_volume is not None:
        (x0, x1), (y0, y1), (z0, z1) = work_volume
        W = P[(P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1) & (P[:, 2] > z0) & (P[:, 2] < z1)]
    else:
        W = P
    d = W @ n
    hv, he = np.histogram(d, bins=np.arange(d.min(), d.max() + 0.004, 0.004))
    k = int(np.argmax(hv))
    layer = W[np.abs(d - 0.5 * (he[k] + he[k + 1])) < 0.006]
    off = float(np.median(layer @ n))
    lat_lo, lat_hi = np.percentile(layer @ r, [1, 99])
    c = c + (off - float(c @ n)) * n
    c = c + (0.5 * (lat_lo + lat_hi) - float(c @ r)) * r
    face_bottom_z = float(np.percentile(layer[:, 2], 1))
    face_top_z = float(np.percentile(layer[:, 2], 99.5))
    search_halfwidth = min(search_halfwidth, 0.5 * float(lat_hi - lat_lo) + 0.02)
    rel = P - c
    out = rel @ n
    side = rel @ r
    m = (out > out_range[0]) & (out < out_range[1]) & (np.abs(side) < search_halfwidth) \
        & (P[:, 2] > face_bottom_z + 0.005) & (P[:, 2] < face_top_z - 0.003)
    H = P[m]
    hs, hz, ho = side[m], P[m, 2], out[m]
    if len(H) < 30:
        return _none(f"only {len(H)} points proud of the face")
    s0, z0 = hs.min(), hz.min()
    iu = ((hs - s0) / cell).astype(int)
    iz = ((hz - z0) / cell).astype(int)
    grid = np.zeros((iu.max() + 1, iz.max() + 1), dtype=bool)
    grid[iu, iz] = True
    lab, nlab = ndimage.label(grid, structure=np.ones((3, 3)))
    pl = lab[iu, iz]
    bars = []
    for k in range(1, nlab + 1):
        sel = pl == k
        if sel.sum() < 20:
            continue
        a_lo, a_hi = np.percentile(hs[sel], [2, 98])
        zl, zh = np.percentile(hz[sel], [1, 99])
        length, height = a_hi - a_lo, zh - zl
        ok = bar_len_range[0] <= length <= bar_len_range[1] and height <= bar_max_height
        bars.append({"sel": sel, "len": float(length), "h": float(height), "zc": float(0.5 * (zl + zh)),
                     "sc": float(0.5 * (a_lo + a_hi)), "zl": float(zl), "zh": float(zh), "ok": ok,
                     "n": int(sel.sum()), "front": float(np.percentile(ho[sel], 95))})
    info = [[round(b["sc"], 3), round(b["zc"], 3), round(b["len"], 3), round(b["h"], 3), b["n"], int(b["ok"])] for b in bars]
    good = [b for b in bars if b["ok"]]
    if not good:
        return _none(f"no bar-shaped blob among {info}")
    # the drawer handles are stacked at one lateral position: keep the bars aligned with the best-seen one
    ref = max(good, key=lambda b: b["n"])
    stack = [b for b in good if abs(b["sc"] - ref["sc"]) < 0.02]
    if len(stack) == 3:
        chosen = sorted(stack, key=lambda b: b["zc"])[1]
    elif len(stack) >= 1:
        chosen = min(stack, key=lambda b: abs(b["zc"] - (face_bottom_z + middle_height)))
    else:
        chosen = min(good, key=lambda b: abs(b["zc"] - (face_bottom_z + middle_height)))
    cen = c + chosen["sc"] * r + (chosen["front"] - bar_half_thickness) * n
    cen[2] = chosen["zc"]
    ev = (f"{len(stack)} stacked, {len(good)} bars of {len(bars)} blobs [s, z, len, h, n, ok]={info}; chosen bar {1000 * chosen['len']:.0f} mm "
          f"long, front {1000 * chosen['front']:.0f} mm proud, centre {np.round(cen, 3).tolist()}; normal "
          f"{'snapped' if snapped else 'fitted'} {np.round(n, 3).tolist()}; front layer {len(layer)} pts at {off:.3f}, "
          f"{1000 * (lat_hi - lat_lo):.0f} mm wide, z {face_bottom_z:.3f}-{face_top_z:.3f}")
    log.info("handle", extra={"data": {"bars": info}})
    return {"route": "found", "handle": _v3(cen), "face_normal": _v3(n), "handle_z_span": [chosen["zl"], chosen["zh"]],
            "n_points": chosen["n"], "bars": info, "evidence": ev}


def _none(why: str) -> Output:
    z = {"x": 0.0, "y": 0.0, "z": 0.0}
    return {"route": "not_found", "handle": z, "face_normal": z, "handle_z_span": [0.0, 0.0],
            "n_points": 0, "bars": [], "evidence": why}
