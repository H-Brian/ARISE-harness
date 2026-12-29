"""Measure where the HELD nut's ring is, from camera depth, relative to the hand.

Look step of a look-correct-look loop (aligning-held-tool-to-hole, specialised to
a held square nut): the scene cameras and the wrist camera see the nut hanging
from the fingers; points in the nut's height band around the hand are matched
against the nut footprint (yaw searched near the expected yaw), giving the ring
centre and the nut yaw in the world. Optionally also returns the correction
that would put the ring centre on the peg axis and the hand pose that applies it.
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
PEG_HALF = 0.016
PEG_HEIGHT = 0.13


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

    def __init__(self, xy: np.ndarray, cell: float = 0.0025):
        self.cell = cell
        self.lo = xy.min(0) - 0.1
        ij = np.floor((xy - self.lo) / cell).astype(int)
        g = np.zeros(ij.max(0) + 80, bool)
        g[ij[:, 0], ij[:, 1]] = True
        d = g.copy()
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                d |= np.roll(np.roll(g, i, 0), j, 1)
        self.g = d

    def hit(self, p: np.ndarray) -> np.ndarray:
        ij = np.floor((p - self.lo) / self.cell).astype(int)
        ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < self.g.shape[0]) & (ij[:, 1] < self.g.shape[1])
        out = np.zeros(len(p), bool)
        out[ok] = self.g[ij[ok, 0], ij[ok, 1]]
        return out


def _score(xy: np.ndarray, tmpl: np.ndarray, occ: "_Occ", c: np.ndarray, yaw: float) -> float:
    ca, sa = np.cos(yaw), np.sin(yaw)
    d = xy - c
    local = np.stack([ca * d[:, 0] + sa * d[:, 1], -sa * d[:, 0] + ca * d[:, 1]], -1)
    precision = float(np.mean(_inside(local, 0.001)))
    world_t = tmpl @ np.array([[ca, sa], [-sa, ca]]) + c
    coverage = float(np.mean(occ.hit(world_t)))
    return precision * coverage


def _blobs_xy(xy: np.ndarray, cell: float = 0.004) -> list[np.ndarray]:
    lo = xy.min(0)
    ij = np.floor((xy - lo) / cell).astype(int)
    grid = np.zeros(ij.max(0) + 1, bool)
    grid[ij[:, 0], ij[:, 1]] = True
    lab, n = label(grid, structure=np.ones((3, 3)))
    ids = lab[ij[:, 0], ij[:, 1]]
    return [np.where(ids == k)[0] for k in range(1, n + 1)]




class Output(TypedDict):
    ring_center: dict[str, float]
    nut_yaw_deg: float
    ring_offset: list[float]
    hand_pose: dict[str, Any]
    fit_score: float
    n_points: int
    error_mm: float
    corrected_pose: dict[str, Any]
    engage_pose: dict[str, Any] | None
    release_pose: dict[str, Any] | None
    route: str


def _rot(q: dict[str, float]) -> Rotation:
    return Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]])


def _q(r: Rotation) -> dict[str, float]:
    x, y, z, w = r.as_quat()
    return {"x": float(x), "y": float(y), "z": float(z), "w": float(w)}


def run(
    ctx: NodeContext,
    expected_offset: list[float],
    expected_yaw_deg: float,
    peg_center: dict[str, float] | None = None,
    tcp_drop_m: float = 0.10,
    yaw_window_deg: float = 20.0,
    shift_window_m: float = 0.015,
    gain: float = 1.0,
    tol_mm: float = 1.5,
    cameras: list[str] | None = None,
    engage_pose: dict[str, Any] | None = None,
    release_pose: dict[str, Any] | None = None,
    rise_m: float = 0.0,
) -> Output:
    obs = ctx.tool("robot.get_observation")
    hand = obs["arms"][0]["ee_pose"]
    hp = np.array([hand["position"][k] for k in "xyz"])
    hand_rot = _rot(hand["rotation"])
    tcp_z = hp[2] - tcp_drop_m
    use = cameras or ["agentview", "frontview"]
    pts = np.concatenate([_cloud(f) for f in obs["cameras"] if f["name"] in use], 0)
    exp_c = hp[:2] + np.asarray(expected_offset, float)
    near = np.linalg.norm(pts[:, :2] - exp_c, axis=1) < 0.09
    band = near & (pts[:, 2] > tcp_z - 0.03) & (pts[:, 2] < tcp_z + 0.025)
    xy = pts[band, :2]
    if len(xy) < 50:
        raise RuntimeError(f"held nut not seen: {len(xy)} points near the expected ring")
    key = np.unique(np.floor(xy / 0.0015).astype(int), axis=0, return_index=True)[1]
    xy = xy[key]
    tmpl = _template_samples()
    occ = _Occ(xy)
    y_exp = np.radians(expected_yaw_deg)
    t_cent = np.zeros(2)
    best = (-1.0, None, None)
    for dyaw in np.radians(np.arange(-yaw_window_deg, yaw_window_deg + 0.1, 2.0)):
        for dx in np.arange(-shift_window_m, shift_window_m + 1e-9, 0.003):
            for dy in np.arange(-shift_window_m, shift_window_m + 1e-9, 0.003):
                c = exp_c + np.array([dx, dy])
                s = _score(xy, tmpl, occ, c, y_exp + dyaw)
                if s > best[0]:
                    best = (s, c, y_exp + dyaw)
    s0, c0, y0 = best
    for step_t, step_y in [(0.0015, 1.0), (0.0007, 0.5), (0.0003, 0.25)]:
        improved = True
        while improved:
            improved = False
            for dyaw in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        if dyaw == 0 and dx == 0 and dy == 0:
                            continue
                        c = c0 + np.array([dx, dy]) * step_t
                        yy = y0 + np.radians(dyaw * step_y)
                        s = _score(xy, tmpl, occ, c, yy)
                        if s > s0 + 1e-9:
                            s0, c0, y0, improved = s, c, yy, True
    yaw = float(np.degrees(np.arctan2(np.sin(y0), np.cos(y0))))
    off = (c0 - hp[:2]).tolist()
    err = 0.0
    corrected = {"position": dict(hand["position"]), "rotation": dict(hand["rotation"])}
    route = "measured"
    if peg_center is not None:
        e = np.array([peg_center["x"], peg_center["y"]]) - c0
        err = float(np.linalg.norm(e) * 1000.0)
        corrected["position"]["x"] = float(hp[0] + gain * e[0])
        corrected["position"]["y"] = float(hp[1] + gain * e[1])
        # a correction of a few millimetres alone is inside the arm's arrival
        # tolerance and would not be executed; riding it on a short rise makes
        # the move long enough, and the arrival slack then lies along z.
        corrected["position"]["z"] = float(hp[2] + rise_m)
        route = "aligned" if err <= tol_mm else "correct"
    def shifted(p: dict[str, Any] | None) -> dict[str, Any] | None:
        if p is None:
            return None
        q = {"position": dict(p["position"]), "rotation": dict(p["rotation"])}
        q["position"]["x"] = corrected["position"]["x"]
        q["position"]["y"] = corrected["position"]["y"]
        return q

    log.info("held_nut", extra={"data": {"ring": c0.tolist(), "yaw": yaw, "score": s0, "n": int(len(xy)), "err_mm": err, "off": off}})
    if s0 < 0.45:
        raise RuntimeError(f"held nut footprint fit too poor: score {s0:.2f} with {len(xy)} points")
    return {
        "ring_center": {"x": float(c0[0]), "y": float(c0[1]), "z": float(tcp_z)},
        "nut_yaw_deg": yaw,
        "ring_offset": off,
        "hand_pose": hand,
        "fit_score": float(s0),
        "n_points": int(len(xy)),
        "error_mm": err,
        "corrected_pose": corrected,
        "engage_pose": shifted(engage_pose),
        "release_pose": shifted(release_pose),
        "route": route,
    }
