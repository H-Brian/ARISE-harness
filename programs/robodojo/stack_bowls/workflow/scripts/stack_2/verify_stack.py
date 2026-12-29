"""Look at the table with the head camera after a placement and report the bowl rim circles (centres, radii, rim
heights): how many separate rims remain and how far the stack's rim rose."""
import logging
from typing import Any, TypedDict

import numpy as np
from scipy.spatial.transform import Rotation

TABLE_Z = 0.74


def pose_matrix(pose):
    if hasattr(pose, "shape"):
        return np.asarray(pose, dtype=np.float64)
    rot, pos = pose["rotation"], pose["position"]
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]]).as_matrix()
    m[:3, 3] = [pos["x"], pos["y"], pos["z"]]
    return m


def camera(observation, name):
    cams = observation.get("cameras") or []
    if isinstance(cams, dict):
        cams = [dict(v, name=k) if "name" not in v else v for k, v in cams.items()]
    return next((c for c in cams if c.get("name") == name), None)


def world_points(cam):
    depth = np.asarray(cam["depth"], dtype=np.float64)
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0.05) & (depth < 3.0)
    z = np.where(valid, depth, 0.0)
    pc = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], axis=-1)
    m = np.asarray(cam["pose_mat"], dtype=np.float64) if cam.get("pose_mat") is not None else pose_matrix(cam["pose"])
    return pc @ m[:3, :3].T + m[:3, 3], valid


def fit_table(world, valid, roi):
    """Table height: the dominant height peak of points inside the table ROI."""
    x, y, z = world[..., 0], world[..., 1], world[..., 2]
    sel = valid & (x > roi[0]) & (x < roi[1]) & (y > roi[2]) & (y < roi[3]) & (z > 0.6) & (z < 0.9)
    zs = z[sel]
    if zs.size < 500:
        return TABLE_Z
    hist, edges = np.histogram(zs, bins=np.arange(0.6, 0.9, 0.002))
    i = int(np.argmax(hist))
    near = zs[np.abs(zs - 0.5 * (edges[i] + edges[i + 1])) < 0.004]
    return float(np.median(near))


def _circle_lsq(p):
    a = np.column_stack([2 * p[:, 0], 2 * p[:, 1], np.ones(len(p))])
    b = (p ** 2).sum(1)
    sol, *_ = np.linalg.lstsq(a, b, rcond=None)
    c = sol[:2]
    r = float(np.sqrt(max(sol[2] + c @ c, 1e-9)))
    return c, r


def find_circles(pts, n_max=3, r_range=(0.045, 0.09), tol=0.006, iters=1500, min_inliers=40, seed=0):
    """Sequential RANSAC circle extraction on XY rim points. Returns list of (center, radius, inlier_idx)."""
    rng = np.random.default_rng(seed)
    remaining = np.arange(len(pts))
    out = []
    for _ in range(n_max):
        if remaining.size < min_inliers:
            break
        p = pts[remaining]
        best, best_n = None, 0
        for _ in range(iters):
            ids = rng.choice(len(p), 3, replace=False)
            a, b, c = p[ids]
            d = 2 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
            if abs(d) < 1e-9:
                continue
            ux = ((a @ a) * (b[1] - c[1]) + (b @ b) * (c[1] - a[1]) + (c @ c) * (a[1] - b[1])) / d
            uy = ((a @ a) * (c[0] - b[0]) + (b @ b) * (a[0] - c[0]) + (c @ c) * (b[0] - a[0])) / d
            r = np.hypot(a[0] - ux, a[1] - uy)
            if not r_range[0] <= r <= r_range[1]:
                continue
            res = np.abs(np.hypot(p[:, 0] - ux, p[:, 1] - uy) - r)
            n = int((res < tol).sum())
            if n > best_n:
                best_n, best = n, (np.array([ux, uy]), r)
        if best is None or best_n < min_inliers:
            break
        c, r = best
        inl = np.abs(np.hypot(p[:, 0] - c[0], p[:, 1] - c[1]) - r) < tol
        for _ in range(3):
            c, r = _circle_lsq(p[inl])
            inl = np.abs(np.hypot(p[:, 0] - c[0], p[:, 1] - c[1]) - r) < tol
        # angular coverage of the inliers (a real rim is seen over most of its circumference)
        ang = np.arctan2(p[inl, 1] - c[1], p[inl, 0] - c[0])
        cover = len(np.unique(np.floor((ang + np.pi) / (2 * np.pi) * 36))) / 36.0
        out.append((c, float(r), remaining[inl], float(cover)))
        # remove everything within the bowl's disc (rim and inside) to avoid re-detecting it
        disc = np.hypot(p[:, 0] - c[0], p[:, 1] - c[1]) < r + 0.012
        remaining = remaining[~disc]
    return out


def detect_bowls(cam, roi=(-0.62, 0.62, -0.36, 0.26), n_max=3, min_h=0.02, max_h=0.12):
    world, valid = world_points(cam)
    table_z = fit_table(world, valid, roi)
    x, y, z = world[..., 0], world[..., 1], world[..., 2]
    inroi = valid & (x > roi[0]) & (x < roi[1]) & (y > roi[2]) & (y < roi[3])
    h = z - table_z
    band = inroi & (h > min_h) & (h < max_h)
    pts = world[band]
    if len(pts) < 50:
        return table_z, [], {"n_band": int(len(pts))}
    # rim points: the top few mm of each local structure. Use a local-max height filter on a coarse XY grid.
    g = 0.01
    keys = np.floor(pts[:, :2] / g).astype(int)
    order = np.lexsort((keys[:, 1], keys[:, 0]))
    from collections import defaultdict
    cellmax = defaultdict(float)
    for (i, j), zz in zip(map(tuple, keys), pts[:, 2]):
        if zz > cellmax[(i, j)]:
            cellmax[(i, j)] = zz
    # neighbourhood max (5x5 cells = 5 cm) -> rim points are those within 6 mm of the local max
    nb = {}
    for (i, j) in cellmax:
        nb[(i, j)] = max(cellmax.get((i + a, j + b), 0.0) for a in (-2, -1, 0, 1, 2) for b in (-2, -1, 0, 1, 2))
    loc = np.array([nb[(i, j)] for (i, j) in map(tuple, keys)])
    rim = pts[pts[:, 2] > loc - 0.006]
    hi = float(np.percentile(rim[:, 2], 90))
    circles = find_circles(rim[:, :2], n_max=n_max)
    bowls = []
    for c, r, idx, cover in circles:
        rz = rim[idx, 2]
        bowls.append({"center": [float(c[0]), float(c[1])], "radius": float(r),
                      "rim_z": float(np.percentile(rz, 70)), "n": int(len(idx)), "cover": cover})
    return table_z, bowls, {"n_band": int(len(pts)), "n_rim": int(len(rim)), "rim_hi": float(hi)}

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    n_bowls: int
    bowls: list


def run(ctx, observation: Any, stage: int = 1) -> Output:
    cam = camera(observation, "cam_head")
    table_z, bowls, dbg = detect_bowls(cam)
    route = "complete" if len(bowls) == 1 else "more"
    log.info("after_place", extra={"data": {"route": route, "table_z": table_z, "bowls": bowls, "dbg": dbg}})
    return {"route": route, "n_bowls": len(bowls), "bowls": bowls}
