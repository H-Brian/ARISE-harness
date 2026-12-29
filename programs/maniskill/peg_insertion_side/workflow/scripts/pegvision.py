"""Camera-only geometry for the peg-in-side-hole task (shared by the graph's script nodes).

Everything here takes one camera dict as delivered by robot.get_observation (rgb, metric depth, 3x3 K and the
camera-to-base pose in the OpenCV optical convention) and returns metric quantities in the robot-base frame.
No simulator state is read.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

UP = np.array([0.0, 0.0, 1.0])


# ----------------------------------------------------------------------------- camera helpers

def cam_by_name(observation: dict[str, Any], name: str) -> dict[str, Any] | None:
    cams = (observation or {}).get("cameras") or []
    if isinstance(cams, dict):
        cams = [dict(v, name=k) for k, v in cams.items()]
    return next((c for c in cams if c.get("name") == name), None)


def pose_matrix(p: Any) -> np.ndarray:
    m = np.eye(4)
    if isinstance(p, dict) and "pose" in p and "position" not in p:
        p = p["pose"]
    if isinstance(p, dict):
        r, t = p["rotation"], p["position"]
        m[:3, :3] = Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix()
        m[:3, 3] = [t["x"], t["y"], t["z"]]
        return m
    a = np.asarray(p, dtype=np.float64)
    if a.shape == (4, 4):
        return a
    a = a.reshape(-1)
    m[:3, :3] = Rotation.from_quat([a[4], a[5], a[6], a[3]]).as_matrix()
    m[:3, 3] = a[:3]
    return m


def pose_dict(m: np.ndarray) -> dict[str, Any]:
    x, y, z, w = Rotation.from_matrix(m[:3, :3]).as_quat()
    p = m[:3, 3]
    return {"position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])},
            "rotation": {"w": float(w), "x": float(x), "y": float(y), "z": float(z)}}


def cam_pose(cam: dict[str, Any]) -> np.ndarray:
    if cam.get("pose_mat") is not None:
        return np.asarray(cam["pose_mat"], dtype=np.float64)
    return pose_matrix(cam["pose"])


def cam_arrays(cam: dict[str, Any]):
    rgb = np.asarray(cam.get("rgb") if cam.get("rgb") is not None else cam["images"]["rgb"])
    depth = np.asarray(cam.get("depth") if cam.get("depth") is not None else cam["images"]["depth"],
                       dtype=np.float64)
    K = np.asarray(cam["intrinsics"], dtype=np.float64)
    return rgb, depth, K, cam_pose(cam)


def backproject(depth: np.ndarray, K: np.ndarray, T: np.ndarray) -> np.ndarray:
    """[H,W,3] base-frame points (NaN where depth is invalid)."""
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)   # pixel centres
    z = np.where(depth > 0, depth, np.nan)
    pc = np.stack([(us - K[0, 2]) * z / K[0, 0], (vs - K[1, 2]) * z / K[1, 1], z], axis=-1)
    return pc @ T[:3, :3].T + T[:3, 3]


def pixel_ray(u: float, v: float, K: np.ndarray, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d = np.array([(u + 0.5 - K[0, 2]) / K[0, 0], (v + 0.5 - K[1, 2]) / K[1, 1], 1.0])
    d = T[:3, :3] @ d
    return T[:3, 3].copy(), d / np.linalg.norm(d)


def project(P: np.ndarray, K: np.ndarray, T: np.ndarray) -> np.ndarray:
    Ti = np.linalg.inv(T)
    pc = np.asarray(P, dtype=np.float64).reshape(-1, 3) @ Ti[:3, :3].T + Ti[:3, 3]
    return np.stack([K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2] - 0.5, K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2] - 0.5],
                    axis=1)


def hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = rgb.astype(np.float64) / 255.0
    mx, mn = x.max(-1), x.min(-1)
    d = mx - mn + 1e-9
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60.0
    s = np.where(mx > 0, (mx - mn) / (mx + 1e-9), 0)
    return h, s, mx


# ----------------------------------------------------------------------------- the peg

def find_peg(cam: dict[str, Any], *, table_z: float = 0.0, min_h: float = 0.006, max_h: float = 0.075,
             region: Any = ((0.30, 0.95), (-0.55, 0.20))) -> dict[str, Any]:
    """The peg lying on the table, from one depth camera: points standing min_h..max_h above the table, the
    largest blob, its long axis and its orange (head) end.

    Returns center (3), axis toward the head (3, horizontal), half_length, half_width, top_z, plus evidence."""
    rgb, depth, K, T = cam_arrays(cam)
    P = backproject(depth, K, T)
    hgt = P[..., 2] - table_z
    (x0, x1), (y0, y1) = region
    m = (np.isfinite(hgt) & (hgt > min_h) & (hgt < max_h) & (P[..., 0] > x0) & (P[..., 0] < x1)
         & (P[..., 1] > y0) & (P[..., 1] < y1))
    H, S, V = hsv(rgb)
    pegcol = ((S < 0.25) & (V > 0.45)) | ((S > 0.35) & ((H < 16.0) | (H > 340.0)))   # white tail / orange head
    m = ndimage.binary_opening(m & pegcol, iterations=1)
    lab, n = ndimage.label(m)
    if n == 0:
        return {"found": False, "why": "no peg-coloured pixels stand above the table in the search region"}
    sizes = ndimage.sum(m, lab, index=np.arange(1, n + 1))
    k = int(np.argmax(sizes)) + 1
    blob = lab == k
    Q = P[blob]
    hb, sb, vb = H[blob], S[blob], V[blob]
    white = (sb < 0.25) & (vb > 0.45)
    orange = (sb > 0.35) & ((hb < 16.0) | (hb > 340.0))
    top = Q[:, 2].max()
    # axis from the top face (all faces would do, top is the cleanest)
    topm = Q[:, 2] > top - 0.006
    T2 = Q[topm][:, :2]
    c2 = T2.mean(0)
    w, v = np.linalg.eigh(np.cov((T2 - c2).T))
    ax = v[:, -1]
    s_all = (Q[:, :2] - c2) @ ax
    so = s_all[orange].mean() if orange.sum() > 20 else None
    sw = s_all[white].mean() if white.sum() > 20 else None
    if so is not None and sw is not None:
        sign = 1.0 if so > sw else -1.0
        head_ev = "orange vs white"
    elif so is not None:
        sign = 1.0 if so > np.median(s_all) else -1.0
        head_ev = "orange only"
    elif sw is not None:
        sign = -1.0 if sw > np.median(s_all) else 1.0
        head_ev = "white only"
    else:
        return {"found": False, "why": "blob has neither orange nor white pixels"}
    ax = ax * sign
    s_all = s_all * sign
    lo, hi = np.percentile(s_all, [0.5, 99.5])
    perp = np.array([-ax[1], ax[0]])
    t_top = (T2 - c2) @ perp
    tlo, thi = np.percentile(t_top, [1, 99])
    half_len = 0.5 * (hi - lo)
    c_xy = c2 + ax * 0.5 * (lo + hi) + perp * 0.5 * (tlo + thi)
    half_w = 0.5 * top
    center = np.array([c_xy[0], c_xy[1], table_z + half_w])
    axis = np.array([ax[0], ax[1], 0.0])
    return {"found": True, "center": center, "axis": axis, "half_length": float(half_len),
            "half_width": float(half_w), "top_z": float(top), "pixels": int(blob.sum()),
            "orange_px": int(orange.sum()), "white_px": int(white.sum()), "head_evidence": head_ev,
            "top_width": float(thi - tlo)}


# ----------------------------------------------------------------------------- the box face and its hole

def fit_face(P: np.ndarray, facing: np.ndarray, rng: np.random.Generator, iters: int = 400, tol: float = 0.004,
             max_dev_deg: float = 45.0):
    best = None
    cos_max = np.cos(np.radians(max_dev_deg))
    n = len(P)
    for _ in range(iters):
        a, b = P[rng.choice(n, 2, replace=False)]
        d = b - a
        d[2] = 0.0
        if np.linalg.norm(d) < 0.02:
            continue
        nn = np.cross(d, UP)
        nn /= np.linalg.norm(nn)
        if nn @ facing < 0:
            nn = -nn
        if nn @ facing < cos_max:
            continue
        cnt = int((np.abs((P - a) @ nn) < tol).sum())
        if best is None or cnt > best[0]:
            best = (cnt, a, nn)
    if best is None:
        return None
    _, a, nn = best
    for _ in range(3):   # refine a vertical plane on the inliers (normal kept horizontal)
        inl = np.abs((P - a) @ nn) < tol
        Q = P[inl]
        c = Q.mean(0)
        X = (Q - c)[:, :2]
        w, v = np.linalg.eigh(X.T @ X)
        nn2 = np.array([v[0, 0], v[1, 0], 0.0])
        if nn2 @ facing < 0:
            nn2 = -nn2
        nn, a = nn2, c
    return a, nn


def find_hole(cam: dict[str, Any], *, table_z: float = 0.0, region: Any = ((0.35, 0.90), (0.0, 0.70), (0.01, 0.30)),
              facing: Any = (0.0, -1.0, 0.0), tol: float = 0.004, hole_tol: float = 0.002,
              seed: int = 0) -> dict[str, Any]:
    """The box's front face (largest vertical plane facing the camera side) and the square hole in it.

    Returns hole_center (on the face plane), axis (horizontal, pointing INTO the hole), face_right, the face's
    horizontal extent and top, and the hole's measured size."""
    rgb, depth, K, T = cam_arrays(cam)
    P = backproject(depth, K, T)
    (x0, x1), (y0, y1), (z0, z1) = region
    valid = np.isfinite(P[..., 2])
    inbox = valid & (P[..., 0] > x0) & (P[..., 0] < x1) & (P[..., 1] > y0) & (P[..., 1] < y1) \
        & (P[..., 2] > table_z + z0) & (P[..., 2] < table_z + z1)
    pts = P[inbox]
    if len(pts) < 300:
        return {"found": False, "why": f"{len(pts)} points in the box region"}
    rng = np.random.default_rng(seed)
    f = np.asarray(facing, dtype=np.float64)
    f /= np.linalg.norm(f)
    sub = pts[:: max(1, len(pts) // 20000)]
    fit = fit_face(sub, f, rng, tol=tol)
    if fit is None:
        return {"found": False, "why": "no vertical plane facing the camera"}
    c, n = fit
    dist = np.where(valid, (P - c) @ n, np.nan)     # + = in front of the face (toward the camera)
    face = inbox & (np.abs(dist) < tol)
    lab, nl = ndimage.label(ndimage.binary_closing(face, iterations=1))
    if nl == 0:
        return {"found": False, "why": "face has no pixels"}
    sizes = ndimage.sum(face, lab, index=np.arange(1, nl + 1))
    fm = lab == (int(np.argmax(sizes)) + 1)
    fm &= face
    filled = ndimage.binary_fill_holes(ndimage.binary_closing(fm, iterations=2))
    hole = filled & ~(inbox & (np.abs(dist) < hole_tol))
    hole = ndimage.binary_opening(hole, iterations=1)
    lab2, n2 = ndimage.label(hole)
    right = np.cross(-n, UP)
    right /= np.linalg.norm(right)
    F = P[fm]
    fs = (F - c) @ right
    flo, fhi = np.percentile(fs, [0.5, 99.5])
    ftop = float(np.percentile(F[:, 2], 99.5))
    out = {"found": False, "face_point": c, "face_normal": n, "axis": -n, "face_right": right,
           "face_width": float(fhi - flo), "face_top": ftop, "face_center_s": float(0.5 * (flo + fhi)),
           "face_px": int(fm.sum())}
    if n2 == 0:
        out["why"] = "no hole inside the face"
        return out
    sizes2 = ndimage.sum(hole, lab2, index=np.arange(1, n2 + 1))
    hm = lab2 == (int(np.argmax(sizes2)) + 1)
    # hole pixels' rays onto the face plane -> (s, z) on the face; the square's extent from its samples,
    # widened by half a pixel footprint on each side
    vs, us = np.nonzero(hm)
    vs, us = vs + 0.5, us + 0.5
    o = T[:3, 3]
    dirs = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones_like(us, dtype=np.float64)], 1)
    dirs = dirs @ T[:3, :3].T
    t = ((c - o) @ n) / (dirs @ n)
    X = o + dirs * t[:, None]
    s = (X - c) @ right
    zz = X[:, 2]
    rng_ = np.linalg.norm(X - o, axis=1).mean()
    pix = rng_ / K[0, 0]
    slo, shi = s.min() - 0.5 * pix, s.max() + 0.5 * pix
    zlo, zhi = zz.min() - 0.5 * pix, zz.max() + 0.5 * pix
    sc, zc = 0.5 * (slo + shi), 0.5 * (zlo + zhi)
    hc = c + right * sc
    hc = hc - ((hc - c) @ n) * n
    hc[2] = zc
    out.update({"found": True, "hole_center": hc, "hole_w": float(shi - slo), "hole_h": float(zhi - zlo),
                "hole_px": int(hm.sum()), "pixel_m": float(pix)})
    return out


# ----------------------------------------------------------------------------- motion helpers (public TCP frame)

def topdown_rot(yaw: float) -> np.ndarray:
    """Hand pointing straight down (tool z = world -z). On this arm the jaws close along the public tool x axis,
    so the free direction between the fingers is tool y; ``yaw`` is the heading of tool y (x = y cross z).
    The task's start pose is yaw = -pi/2 (tool x = world +x, tool y = world -y)."""
    y = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    x = np.cross(y, z)
    return np.stack([x, y, z], axis=1)


def wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def ee_matrix(ctx: Any, arm_id: int = 0) -> np.ndarray:
    return pose_matrix(ctx.tool("robot.get_ee_pose", arm_id=arm_id))


def pose_error(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    c = (np.trace(a[:3, :3].T @ b[:3, :3]) - 1.0) / 2.0
    return float(np.linalg.norm(a[:3, 3] - b[:3, 3])), float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def wait_still(ctx: Any, arm_id: int = 0, tol_m: float = 0.0005, tol_deg: float = 0.2, chunk: int = 1,
               max_steps: int = 12) -> int:
    prev = ee_matrix(ctx, arm_id)
    waited = 0
    while waited < max_steps:
        ctx.tool("robot.wait_steps", steps=int(chunk))
        waited += int(chunk)
        cur = ee_matrix(ctx, arm_id)
        dp, da = pose_error(prev, cur)
        if dp < tol_m and da < tol_deg:
            break
        prev = cur
    return waited


def servo(ctx: Any, T: np.ndarray, arm_id: int = 0, max_steps: int = 60) -> dict[str, Any]:
    """Straight servo move to T (robot.go_to_pose on this arm: the same OSC servo as go_to_pose_cartesian, with a
    tick budget so a crawling move cannot eat the episode); a stall or non-convergence is reported, not raised
    (the caller measures where the hand actually is)."""
    try:
        ctx.tool("robot.go_to_pose", pose=pose_dict(T), arm_id=arm_id, max_steps=int(max_steps))
        status = "reached"
    except Exception as exc:   # ToolError: stalled / not_converged - the hand's own reading decides
        status = f"incomplete: {str(exc)[:160]}"
    got = ee_matrix(ctx, arm_id)
    dp, da = pose_error(got, T)
    return {"status": status, "pos_err_m": dp, "rot_err_deg": da, "achieved": got}


def vec(v: Any) -> np.ndarray:
    if isinstance(v, dict):
        return np.array([v["x"], v["y"], v["z"]], dtype=np.float64)
    return np.asarray(v, dtype=np.float64).reshape(3)


def jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x


def yaw_of(T: np.ndarray) -> float:
    """Heading of tool y for a hand pointing (roughly) down."""
    y = T[:3, 1]
    return float(np.arctan2(y[1], y[0]))


def servo_turning(ctx: Any, T: np.ndarray, target_yaw: float, arm_id: int = 0, max_turn: float = np.radians(120),
                  max_steps: int = 90,
                  yaw_at_j7_zero: float = np.radians(-135.0)) -> dict[str, Any]:
    """Servo to T, turning the wrist the way joint 7 allows: the servo always takes the shorter rotation, so a turn
    of more than max_turn is split with intermediate headings along the unwrapped path. The current heading is
    unwrapped with joint 7's reading (yaw = yaw_at_j7_zero - j7)."""
    cur = ee_matrix(ctx, arm_id)
    js = ctx.tool("robot.get_joint_state", arm_id=arm_id)
    q7 = None
    try:
        q7 = float(_joint_list(js)[6])
    except Exception:
        q7 = None
    y_now = (yaw_at_j7_zero - q7) if q7 is not None else yaw_of(cur)
    # bring the measured heading onto the same branch as the unwrapped estimate
    y_meas = yaw_of(cur)
    y_now = y_meas + 2 * np.pi * round((y_now - y_meas) / (2 * np.pi))
    delta = float(target_yaw) - y_now
    n = int(np.ceil(abs(delta) / max_turn)) if abs(delta) > max_turn else 1
    res = None
    for k in range(1, n + 1):
        W = T.copy()
        if k < n:
            f = k / n
            W[:3, 3] = cur[:3, 3] + f * (T[:3, 3] - cur[:3, 3])
            W[:3, :3] = topdown_rot(y_now + f * delta)
        res = servo(ctx, W, arm_id, max_steps=max_steps)
    return res


def _joint_list(js: Any) -> list:
    if isinstance(js, dict):
        for key in ("positions", "joint_positions", "position"):
            if key in js:
                return list(js[key])
        for key in ("joints", "arms"):
            if key in js:
                v = js[key]
                if isinstance(v, list) and v and isinstance(v[0], dict):
                    return [float(j.get("position", j.get("value", 0.0))) for j in v]
                return _joint_list(v[0] if isinstance(v, list) else v)
    return list(js)


# ----------------------------------------------------------------------------- the held peg (hand camera)

def measure_held(cam: dict[str, Any], T_tcp: np.ndarray, half_width: float, head_y_prior: float,
                 max_range: float = 0.20, head_prior: Any = None, axis_prior: Any = None) -> dict[str, Any]:
    """The held bar's top face as the hand camera sees it, in the TCP frame (tool y ~ along the bar, tool z down).

    Peg-coloured pixels within max_range of the camera; the top face is the layer nearest the hand (smallest tool
    z); a line fitted through it gives the bar's heading (x vs y) and pitch (z vs y), its mean x the sideways
    offset. The axis lies half_width below the top face. Returns head_in_tcp (at the prior's distance along the
    axis) and axis_in_tcp (unit, pointing to the head)."""
    rgb, depth, K, Tc = cam_arrays(cam)
    H, S, V = hsv(rgb)
    # white tail (brighter and bluer than the grey fingers) or orange head
    pegcol = ((S < 0.15) & (V > 0.84)) | ((S > 0.35) & ((H < 16.0) | (H > 340.0)))
    m = pegcol & (depth > 0) & (depth < max_range)
    m[:4, :] = m[-4:, :] = m[:, :4] = m[:, -4:] = False   # a face cut by the image border is not its edge
    m = ndimage.binary_erosion(m, iterations=2)     # drop edge pixels (mixed depth)
    if m.sum() < 400:
        return {"found": False, "why": f"{int(m.sum())} peg pixels near the hand"}
    P = backproject(depth, K, Tc)[m]
    is_or = ((S > 0.35) & ((H < 16.0) | (H > 340.0)))[m]
    vv, uu = np.nonzero(m)
    hgt, wid = depth.shape
    nearb = (vv < 10) | (uu < 10) | (vv >= hgt - 10) | (uu >= wid - 10)
    Ti = np.linalg.inv(T_tcp)
    Q = P @ Ti[:3, :3].T + Ti[:3, 3]
    keep = (Q[:, 2] > 0.06) & (Q[:, 2] < 0.16)
    Q, nearb, is_or = Q[keep], nearb[keep], is_or[keep]
    if len(Q) < 300:
        return {"found": False, "why": f"{len(Q)} peg points at the jaws' height"}
    ztop = np.percentile(Q[:, 2], 2)
    sel0 = np.abs(Q[:, 2] - ztop) < 0.004
    top, tb, tor = Q[sel0], nearb[sel0], is_or[sel0]
    # the top face lies within half_width of the bar's centre line across; reject stragglers
    xm = np.median(top[:, 0])
    sel1 = np.abs(top[:, 0] - xm) < half_width + 0.004
    top, tb, tor = top[sel1], tb[sel1], tor[sel1]
    if len(top) < 200:
        return {"found": False, "why": f"{len(top)} top-face points"}
    y = top[:, 1]
    A = np.stack([np.ones_like(y), y - y.mean()], 1)
    cz, *_ = np.linalg.lstsq(A, top[:, 2], rcond=None)
    # across-centre per 4 mm slice along the bar: midpoint of its two long edges, kept only where the slice shows
    # (nearly) the full width - a slice cut by a finger or the image border would bias the centre
    bins = np.arange(y.min(), y.max() + 0.004, 0.004)
    ys, xs, ws, los, lcut, rcut = [], [], [], [], [], []
    for b0 in bins[:-1]:
        sel = (y >= b0) & (y < b0 + 0.004)
        if sel.sum() < 30:
            continue
        xsl = top[sel, 0]
        lo_, hi_ = np.percentile(xsl, [2, 98])
        med = np.median(xsl)
        ys.append(float(np.mean(y[sel])))
        xs.append(0.5 * (lo_ + hi_))
        ws.append(hi_ - lo_)
        los.append(lo_)
        lcut.append(bool((tb[sel] & (xsl < med)).any()))     # the -x edge reaches the image border
        rcut.append(bool((tb[sel] & (xsl >= med)).any()))    # the +x edge reaches the image border
    ys, xs, ws, los = np.array(ys), np.array(xs), np.array(ws), np.array(los)
    lcut, rcut = np.array(lcut, dtype=bool), np.array(rcut, dtype=bool)
    inner = np.zeros(len(ys), dtype=bool)
    if len(ys):
        inner = (ys > y.min() + 0.006) & (ys < y.max() - 0.006) & (np.abs(ys) > 0.015)   # off the ends and jaws
    # full-width slices: both edges seen and the known width (less the ~3.5 mm the erosion takes)
    w_full = 2.0 * half_width - 0.0035
    full = inner & ~lcut & ~rcut & (np.abs(ws - w_full) < 0.003) if len(ys) else inner
    # one-edge slices: the -x edge (the camera sits on that side and always sees it) plus the known half width
    left = inner & ~lcut
    yh = head_y_prior
    if full.sum() >= 4 and np.ptp(ys[full]) > 0.015:
        B = np.stack([np.ones(int(full.sum())), ys[full] - y.mean()], 1)
        cx, *_ = np.linalg.lstsq(B, xs[full], rcond=None)
        x_src = "both edges"
        x_head = cx[0] + cx[1] * (yh - y.mean())
        slope_x = cx[1]
        lo, hi = -0.5 * float(np.median(ws[full])), 0.5 * float(np.median(ws[full]))
    elif left.sum() >= 5 and np.ptp(ys[left]) > 0.02:
        B = np.stack([np.ones(int(left.sum())), ys[left] - y.mean()], 1)
        cx, *_ = np.linalg.lstsq(B, los[left] + half_width - 0.00175, rcond=None)
        x_src = "-x edge"
        x_head = cx[0] + cx[1] * (yh - y.mean())
        slope_x = cx[1]
        lo, hi = -half_width, half_width
    elif head_prior is not None and axis_prior is not None:
        hp, ap = np.asarray(head_prior, dtype=float), np.asarray(axis_prior, dtype=float)
        x_src = "prior"
        x_head = float(hp[0])
        slope_x = float(ap[0] / ap[1]) if abs(ap[1]) > 1e-6 else 0.0
        lo, hi = -half_width, half_width
    else:
        return {"found": False, "why": f"{int(full.sum())} full-width slices and no prior"}
    sgn = 1.0 if head_y_prior > 0 else -1.0
    # along the bar: a landmark whose place on the bar is known - the orange/white boundary (the bar's centre)
    # or the white tail's end - gives the head's distance from the TCP (and shows the bar sliding in the jaws)
    y_land, land = None, None
    if tor.sum() > 300 and (~tor).sum() > 300:
        yo, yw = np.median(y[tor]), np.median(y[~tor])
        if np.sign(yo - yw) == sgn:                  # orange lies toward the head
            bnd = []
            for b0 in np.arange(y.min(), y.max(), 0.002):
                sl = (y >= b0) & (y < b0 + 0.002)
                if sl.sum() > 20:
                    bnd.append((b0 + 0.001, float(tor[sl].mean())))
            bnd = np.array(bnd)
            if len(bnd) > 4:
                f = bnd[:, 1] if sgn > 0 else bnd[::-1, 1]
                yy = bnd[:, 0] if sgn > 0 else bnd[::-1, 0]
                k = np.nonzero(f >= 0.5)[0]
                if len(k) and k[0] > 0:
                    j = k[0]
                    y_land = float(yy[j - 1] + (yy[j] - yy[j - 1]) * (0.5 - f[j - 1]) / max(f[j] - f[j - 1], 1e-6))
                    land = "colour boundary"
    if y_land is None and (~tor).sum() > 300:
        tail_side = y.min() if sgn > 0 else y.max()
        near_end = np.abs(y - tail_side) < 0.004
        if not tb[near_end].any() and not tor[near_end].any() and abs(tail_side) > 0.02:
            y_land = float(tail_side)
            land = "tail end"
    d = np.array([slope_x, 1.0, cz[1]]) * sgn
    d /= np.linalg.norm(d)
    head = np.array([x_head, yh, cz[0] + cz[1] * (yh - y.mean()) + half_width])
    return {"found": True, "head_in_tcp": head, "axis_in_tcp": d, "top_points": int(len(top)), "across": x_src,
            "yaw_deg": float(np.degrees(np.arctan(slope_x))), "pitch_deg": float(np.degrees(np.arctan(cz[1]))),
            "face_width": float(hi - lo), "y_span": [float(y.min()), float(y.max())],
            "landmark": land, "y_landmark": y_land}

