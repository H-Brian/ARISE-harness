"""Locate the square nut (centre, yaw, handle) and the square peg from scene-camera depth.

Adapted from perceiving-objects-by-height: every valid depth pixel of the fixed
scene cameras (agentview + frontview) is back-projected to the robot-base frame,
the table plane is fitted, and objects are separated by height above it:

* peg  - the only thing standing ~0.13 m tall; its centre is the mid-range of the
  points on its top face (the top face is seen whole from both cameras).
* nut  - the flat ~0.02 m part; its top-face points are matched against the
  nut's known footprint (square ring + handle) over yaw and translation, which
  gives the ring centre, the yaw and which side the handle is on.

No privileged state is read: everything comes from camera depth and poses.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.ndimage import label
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)

# Square-nut footprint in its own frame (x towards the handle): (cx, cy, hx, hy).
NUT_RECTS = [
    (-0.0333, 0.0, 0.0105, 0.0437),
    (0.0, 0.0333, 0.0312, 0.0105),
    (0.0, -0.0333, 0.0312, 0.0105),
    (0.0333, 0.0, 0.0105, 0.0437),
    (0.054, 0.0, 0.0253, 0.0159),
]
HANDLE_X = 0.054
# Where the fingers go on the handle: 6 mm further out than the handle box's
# centre, so the open finger bodies (half-width ~0.011 m along the handle) clear
# the ring's outer edge at 0.0437 m by ~5 mm even with a 1-2 mm fit error.
GRASP_X = 0.060
PEG_HALF = 0.016
PEG_HEIGHT = 0.13


class Output(TypedDict):
    table_z: float
    nut_center: dict[str, float]
    nut_yaw_deg: float
    handle_point: dict[str, float]
    peg_center: dict[str, float]
    peg_top_z: float
    fit_score: float
    n_nut_points: int
    n_peg_points: int


def _pose_matrix(pose: dict[str, Any]) -> np.ndarray:
    rot, pos = pose["rotation"], pose["position"]
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]]).as_matrix()
    m[:3, 3] = [pos["x"], pos["y"], pos["z"]]
    return m


def _cloud(frame: dict[str, Any]) -> np.ndarray:
    depth = np.asarray(frame["depth"], dtype=np.float64)
    k = np.asarray(frame["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0.05) & (depth < 4.0)
    z = depth[valid]
    cam = np.stack([(us[valid] - k[0, 2]) * z / k[0, 0], (vs[valid] - k[1, 2]) * z / k[1, 1], z], -1)
    m = _pose_matrix(frame["pose"])
    return cam @ m[:3, :3].T + m[:3, 3]


def _table_z(pts: np.ndarray) -> float:
    z = pts[:, 2]
    z = z[(z > -0.3) & (z < 0.2)]
    hist, edges = np.histogram(z, bins=np.arange(-0.3, 0.2, 0.002))
    i = int(np.argmax(hist))
    near = z[(z > edges[i] - 0.004) & (z < edges[i + 1] + 0.004)]
    return float(np.median(near))


def _inside(local: np.ndarray, margin: float = 0.0) -> np.ndarray:
    ok = np.zeros(len(local), bool)
    for cx, cy, hx, hy in NUT_RECTS:
        ok |= (np.abs(local[:, 0] - cx) <= hx + margin) & (np.abs(local[:, 1] - cy) <= hy + margin)
    return ok


def _template_samples(step: float = 0.003) -> np.ndarray:
    xs, ys = np.meshgrid(np.arange(-0.05, 0.085, step), np.arange(-0.05, 0.05, step))
    p = np.stack([xs.ravel(), ys.ravel()], -1)
    return p[_inside(p)]


class _Occ:
    """Dilated occupancy grid of observed points (cell 2.5 mm, one-cell dilation)."""

    def __init__(self, xy: np.ndarray, cell: float = 0.0025, dilate: int = 1):
        self.cell = cell
        self.lo = xy.min(0) - 0.1
        ij = np.floor((xy - self.lo) / cell).astype(int)
        g = np.zeros(ij.max(0) + 80, bool)
        g[ij[:, 0], ij[:, 1]] = True
        d = g.copy()
        for i in range(-dilate, dilate + 1):
            for j in range(-dilate, dilate + 1):
                d |= np.roll(np.roll(g, i, 0), j, 1)
        self.g = d

    def hit(self, p: np.ndarray) -> np.ndarray:
        ij = np.floor((p - self.lo) / self.cell).astype(int)
        ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < self.g.shape[0]) & (ij[:, 1] < self.g.shape[1])
        out = np.zeros(len(p), bool)
        out[ok] = self.g[ij[ok, 0], ij[ok, 1]]
        return out


def _score(xy: np.ndarray, tmpl: np.ndarray, occ: "_Occ", c: np.ndarray, yaw: float,
           free: "_Occ | None" = None, inner: np.ndarray | None = None) -> float:
    ca, sa = np.cos(yaw), np.sin(yaw)
    d = xy - c
    local = np.stack([ca * d[:, 0] + sa * d[:, 1], -sa * d[:, 0] + ca * d[:, 1]], -1)
    precision = float(np.mean(_inside(local, 0.001)))
    rot = np.array([[ca, sa], [-sa, ca]])
    world_t = tmpl @ rot + c
    coverage = float(np.mean(occ.hit(world_t)))
    score = precision * coverage
    if free is not None and inner is not None:
        # bare table seen where the template puts nut material is evidence against it
        score *= 1.0 - float(np.mean(free.hit(inner @ rot + c)))
    return score


def _inner_samples(step: float = 0.003, margin: float = 0.003) -> np.ndarray:
    xs, ys = np.meshgrid(np.arange(-0.05, 0.085, step), np.arange(-0.05, 0.05, step))
    p = np.stack([xs.ravel(), ys.ravel()], -1)
    return p[_inside(p, -margin)]


def _thin(xy: np.ndarray, cell: float) -> np.ndarray:
    key = np.floor(xy / cell).astype(int)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    out = np.zeros((inv.max() + 1, 2))
    np.add.at(out, inv, xy)
    return out / np.bincount(inv)[:, None]


def _blobs_xy(xy: np.ndarray, cell: float = 0.004) -> list[np.ndarray]:
    lo = xy.min(0)
    ij = np.floor((xy - lo) / cell).astype(int)
    grid = np.zeros(ij.max(0) + 1, bool)
    grid[ij[:, 0], ij[:, 1]] = True
    lab, n = label(grid, structure=np.ones((3, 3)))
    ids = lab[ij[:, 0], ij[:, 1]]
    return [np.where(ids == k)[0] for k in range(1, n + 1)]


def run(ctx: NodeContext, cameras: list[str] | None = None) -> Output:
    obs = ctx.tool("robot.get_observation")
    use = cameras or ["agentview", "frontview"]
    frames = [c for c in obs["cameras"] if c["name"] in use]
    clouds = [_cloud(f) for f in frames]
    pts = np.concatenate(clouds, 0)
    cam_id = np.concatenate([np.full(len(c), i) for i, c in enumerate(clouds)])
    table_z = _table_z(pts)
    h = pts[:, 2] - table_z
    # stay on the table top (robot base is at x=0; table spans ~x 0.16..0.96)
    on_table = (pts[:, 0] > 0.18) & (pts[:, 0] < 0.98) & (np.abs(pts[:, 1]) < 0.42)

    # ---- peg: top face points --------------------------------------------------
    top = on_table & (h > PEG_HEIGHT - 0.012) & (h < PEG_HEIGHT + 0.006)
    tall = on_table & (h > 0.06) & (h < PEG_HEIGHT + 0.006)
    if top.sum() < 20:
        raise RuntimeError(f"peg not found: {int(top.sum())} top-face points, {int(tall.sum())} tall points")
    txy = pts[top, :2]
    blobs = sorted(_blobs_xy(txy), key=len, reverse=True)
    # all top-band points near the main blob (one camera's clipped sliver can
    # form a separate blob of its own)
    near = np.linalg.norm(txy - np.median(txy[blobs[0]], 0), axis=1) < 0.04
    pxy = txy[near]
    pcam = cam_id[top][near]
    # Each camera can lose part of the top face to its image border; its
    # remaining points then span less than the face. Take every camera's own
    # edge estimates and keep the outermost per side.
    los, his = [], []
    for i in np.unique(pcam):
        q = pxy[pcam == i]
        if len(q) >= 15:
            los.append(np.percentile(q, 2, 0)); his.append(np.percentile(q, 98, 0))
    lo, hi = np.min(los, 0), np.max(his, 0)
    peg_c = (lo + hi) / 2.0
    peg_top = float(np.percentile(h[top][near], 80)) + table_z
    log.info("peg", extra={"data": {"center": peg_c.tolist(), "extent": (hi - lo).tolist(), "n": int(len(pxy))}})

    # ---- nut: top-face points away from the peg -----------------------------------
    far_peg = np.max(np.abs(pts[:, :2] - peg_c), 1) > PEG_HALF + 0.006
    nut_m = on_table & far_peg & (h > 0.006) & (h < 0.09)
    nxy_all = pts[nut_m, :2]
    if len(nxy_all) < 50:
        raise RuntimeError(f"nut not found: {len(nxy_all)} points in the nut height band")
    blobs = sorted(_blobs_xy(nxy_all), key=len, reverse=True)
    nh = h[nut_m][blobs[0]]
    top_h = float(np.percentile(nh, 95))
    nxy = nxy_all[blobs[0]][nh > top_h - 0.006]
    # thin out to ~2 mm grid for speed
    key = np.unique(np.floor(nxy / 0.0015).astype(int), axis=0, return_index=True)[1]
    xy = nxy[key]
    tmpl = _template_samples()
    # Coarse yaw search on a generously dilated occupancy grid: a camera that
    # sees part of the nut only as sparse scan stripes (the other camera's view
    # clipped by its image border) still counts as covering it, so the handle
    # side is not lost. Fine refinement then uses the tight grid.
    occ = _Occ(xy, dilate=3)
    # Coarse points thinned to 5 mm cells so a densely seen part does not outvote
    # a part seen only as a camera's sparse scan stripes.
    xy_c = _thin(xy, 0.005)
    # Free space: bare table seen near the nut.
    tbl = on_table & (np.abs(h) < 0.003) & (np.linalg.norm(pts[:, :2] - xy.mean(0), axis=1) < 0.15)
    free = _Occ(pts[tbl, :2], dilate=0) if tbl.sum() > 10 else None
    inner = _inner_samples()
    t_cent = tmpl.mean(0)
    cen = xy.mean(0)
    best = (-1.0, None, None)
    for yaw in np.deg2rad(np.arange(0, 360, 4.0)):
        ca, sa = np.cos(yaw), np.sin(yaw)
        c00 = cen - np.array([ca * t_cent[0] - sa * t_cent[1], sa * t_cent[0] + ca * t_cent[1]])
        # the point centroid is biased when one camera's view of the nut is clipped
        for dx in np.arange(-0.016, 0.0161, 0.008):
            for dy in np.arange(-0.016, 0.0161, 0.008):
                c0 = c00 + np.array([dx, dy])
                s = _score(xy_c, tmpl, occ, c0, yaw, free, inner)
                if s > best[0]:
                    best = (s, c0, yaw)
    # local refinement
    s0, c0, y0 = best
    occ = _Occ(xy, dilate=1)
    s0 = _score(xy, tmpl, occ, c0, y0, free, inner)
    for step_t, step_y, span in [(0.003, 2.0, 2), (0.0015, 1.0, 2), (0.0007, 0.5, 2)]:
        improved = True
        while improved:
            improved = False
            for dy in np.arange(-span, span + 1) * np.deg2rad(step_y):
                for dx in np.arange(-span, span + 1) * step_t:
                    for dyy in np.arange(-span, span + 1) * step_t:
                        if dy == 0 and dx == 0 and dyy == 0:
                            continue
                        c = c0 + np.array([dx, dyy])
                        s = _score(xy, tmpl, occ, c, y0 + dy, free, inner)
                        if s > s0 + 1e-9:
                            s0, c0, y0, improved = s, c, y0 + dy, True
    yaw = float(np.arctan2(np.sin(y0), np.cos(y0)))
    handle = c0 + GRASP_X * np.array([np.cos(yaw), np.sin(yaw)])
    nut_z = table_z + top_h - 0.01
    log.info("nut", extra={"data": {"center": c0.tolist(), "yaw_deg": np.degrees(yaw), "score": s0, "n": int(len(xy))}})
    if s0 < 0.6:
        raise RuntimeError(f"nut footprint fit too poor: score {s0:.2f}")
    return {
        "table_z": table_z,
        "nut_center": {"x": float(c0[0]), "y": float(c0[1]), "z": nut_z},
        "nut_yaw_deg": float(np.degrees(yaw)),
        "handle_point": {"x": float(handle[0]), "y": float(handle[1]), "z": nut_z},
        "peg_center": {"x": float(peg_c[0]), "y": float(peg_c[1]), "z": float(table_z + PEG_HEIGHT / 2)},
        "peg_top_z": peg_top,
        "fit_score": float(s0),
        "n_nut_points": int(len(xy)),
        "n_peg_points": int(len(pxy)),
    }
