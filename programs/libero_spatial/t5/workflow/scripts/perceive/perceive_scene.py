"""Vision-only scene perception for 'pick up the black bowl on the ramekin, place it on the plate'.

From the fixed agentview RGB-D frame (calibrated pose + intrinsics):
1. back-project every depth pixel to the robot-base frame, keep the table work volume;
2. fit the table plane (lowest strong height peak, trimmed SVD);
3. bowls: connected blobs standing 3-15 cm above the table with a bowl-sized footprint.
   The bowl ON the ramekin is the one whose rim stands highest (the ramekin lifts it
   ~2.5 cm above the bowl that rests on the low cookie box). Its centre is a least-squares
   circle fit to the rim band (top 1.5 cm of the blob);
4. plate: the flat blob (0.4-3 cm tall) with a plate-sized footprint.
Adapted from perceiving-objects-by-height (same plane fit, height band and blob logic).
"""
from typing import Any, TypedDict
import logging
import numpy as np
from scipy.ndimage import binary_opening, label
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    bowl_center: dict
    bowl_rim_z: float
    bowl_radius: float
    plate_center: dict
    plate_top_z: float
    table_z: float
    candidates: list
    evidence: str


def _pose_matrix(pose):
    rot, pos = pose["rotation"], pose["position"]
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]]).as_matrix()
    m[:3, 3] = [pos["x"], pos["y"], pos["z"]]
    return m


def _points(frame):
    depth = np.asarray(frame["depth"], dtype=np.float64)
    if depth.ndim == 3:
        depth = depth[..., 0]
    k = np.asarray(frame["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0)
    z = np.where(valid, depth, 0.0)
    cam = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], axis=-1)
    m = _pose_matrix(frame["pose"])
    return cam @ m[:3, :3].T + m[:3, 3], valid


def _fit_circle(xy):
    a = np.column_stack([2 * xy[:, 0], 2 * xy[:, 1], np.ones(len(xy))])
    b = (xy ** 2).sum(1)
    sol, *_ = np.linalg.lstsq(a, b, rcond=None)
    cx, cy = sol[0], sol[1]
    r = np.sqrt(max(sol[2] + cx ** 2 + cy ** 2, 0.0))
    return np.array([cx, cy]), float(r)


def _robust_circle(xy, r_expect=None, iters=4):
    c, r = _fit_circle(xy)
    for _ in range(iters):
        d = np.abs(np.linalg.norm(xy - c, axis=1) - r)
        keep = d < max(0.004, 2.5 * np.median(d))
        if keep.sum() < 10:
            break
        c, r = _fit_circle(xy[keep])
    return c, r


def perceive(observation, camera_name="agentview"):
    cams = observation.get("cameras") or []
    if isinstance(cams, dict):
        cams = list(cams.values())
    cam = next((c for c in cams if c.get("name") == camera_name), None)
    if cam is None:
        raise RuntimeError(f"no camera {camera_name}")
    world, valid = _points(cam)
    # table work volume in the robot-base frame (in front of the arm's column)
    vol = valid & (world[..., 0] > 0.15) & (world[..., 0] < 1.0) & (np.abs(world[..., 1]) < 0.5) \
        & (world[..., 2] > -0.15) & (world[..., 2] < 0.45)
    pts = world[vol]
    hz = pts[:, 2]
    counts, edges = np.histogram(hz, bins=np.arange(-0.15, 0.45, 0.002))
    i = int(np.argmax(counts))
    seed = 0.5 * (edges[i] + edges[i + 1])
    sel = np.abs(hz - seed) < 0.006
    p0 = pts[sel].mean(0)
    _, _, vt = np.linalg.svd(pts[sel] - p0, full_matrices=False)
    n = vt[2] if vt[2][2] > 0 else -vt[2]
    height = np.where(vol, (world - p0) @ n, np.nan)
    table_z = float(p0[2])

    def blobs(lo, hi, min_px=60):
        m = vol & (height >= lo) & (height <= hi)
        m = binary_opening(m, iterations=1)
        lab, nl = label(m, structure=np.ones((3, 3), bool))
        out = []
        for j in range(1, nl + 1):
            mm = lab == j
            if mm.sum() < min_px:
                continue
            p = world[mm]
            hh = height[mm]
            lo_xy = np.percentile(p[:, :2], 2, axis=0)
            hi_xy = np.percentile(p[:, :2], 98, axis=0)
            out.append({"mask": mm, "pts": p, "h": hh, "ext": hi_xy - lo_xy,
                        "mid": 0.5 * (lo_xy + hi_xy), "top": float(np.percentile(hh, 98)), "n": int(mm.sum())})
        return out

    cands = []
    bowl_blobs = []
    for b in blobs(0.03, 0.15):
        e = float(max(b["ext"]))
        cands.append({"kind": "tall", "mid": b["mid"].tolist(), "ext": b["ext"].tolist(), "top": b["top"], "n": b["n"]})
        if 0.06 <= e <= 0.17 and 0.055 <= b["top"] <= 0.13:
            bowl_blobs.append(b)
    if not bowl_blobs:
        return {"route": "not_found", "evidence": "no bowl-sized blob", "candidates": cands, "table_z": table_z}
    bowl = max(bowl_blobs, key=lambda b: b["top"])
    rim = bowl["h"] >= bowl["top"] - 0.015
    c, r = _robust_circle(bowl["pts"][rim][:, :2])
    if not (0.03 < r < 0.07) or np.linalg.norm(c - bowl["mid"]) > 0.05:
        c, r = bowl["mid"], 0.05
    rim_z = table_z + bowl["top"]

    plate = None
    for b in blobs(0.004, 0.03, min_px=150):
        e = b["ext"]
        cands.append({"kind": "flat", "mid": b["mid"].tolist(), "ext": e.tolist(), "top": b["top"], "n": b["n"]})
        if 0.09 <= max(e) <= 0.18 and min(e) >= 0.07 and b["top"] < 0.03:
            if plate is None or b["n"] > plate["n"]:
                plate = b
    if plate is None:
        return {"route": "not_found", "evidence": "no plate-sized flat blob", "candidates": cands, "table_z": table_z}
    pc, pr = _robust_circle(plate["pts"][:, :2])
    if not (0.04 < pr < 0.09) or np.linalg.norm(pc - plate["mid"]) > 0.04:
        pc = plate["mid"]
    return {
        "route": "found",
        "bowl_center": {"x": float(c[0]), "y": float(c[1]), "z": float(rim_z)},
        "bowl_rim_z": float(rim_z), "bowl_radius": float(r),
        "plate_center": {"x": float(pc[0]), "y": float(pc[1]), "z": float(table_z + plate["top"])},
        "plate_top_z": float(table_z + plate["top"]), "table_z": table_z,
        "candidates": cands,
        "evidence": f"bowl rim r={r*1000:.0f}mm top={bowl['top']*1000:.0f}mm above table; plate {plate['ext'][0]*1000:.0f}x{plate['ext'][1]*1000:.0f}mm",
    }


def run(ctx, cameras: Any, camera_name: str = "agentview") -> Output:
    out = perceive({"cameras": cameras}, camera_name)
    log.info("perceive", extra={"data": {k: v for k, v in out.items() if k != "candidates"}})
    if out["route"] != "found":
        raise RuntimeError(f"perception failed: {out['evidence']} candidates={out['candidates']}")
    return out
