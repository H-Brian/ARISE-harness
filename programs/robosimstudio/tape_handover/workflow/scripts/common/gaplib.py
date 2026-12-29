"""Shared geometry / motion helpers for the tape-handover graph scripts.

Everything here works from the hand's own readings and camera observations; no simulator state.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import label, uniform_filter1d
from scipy.spatial.transform import Rotation

# --------------------------------------------------------------------------- poses


def vec(v: Any) -> np.ndarray:
    if isinstance(v, dict):
        return np.array([v["x"], v["y"], v["z"]], dtype=np.float64)
    return np.asarray(v, dtype=np.float64).reshape(3)


def v3(a: Any) -> dict:
    a = np.asarray(a, dtype=np.float64)
    return {"x": float(a[0]), "y": float(a[1]), "z": float(a[2])}


def mat(pose: Any) -> np.ndarray:
    if isinstance(pose, dict) and "pose" in pose and "position" not in pose:
        pose = pose["pose"]
    if isinstance(pose, dict):
        q = pose["rotation"]
        m = np.eye(4)
        m[:3, :3] = Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()
        m[:3, 3] = vec(pose["position"])
        return m
    return np.asarray(pose, dtype=np.float64).reshape(4, 4)


def pose(m: np.ndarray) -> dict:
    x, y, z, w = Rotation.from_matrix(m[:3, :3]).as_quat()
    p = m[:3, 3]
    return {"position": v3(p), "rotation": {"w": float(w), "x": float(x), "y": float(y), "z": float(z)}}


def frame(z_axis: Any, y_axis: Any, pos: Any) -> np.ndarray:
    """Hand pose from its approach (TCP z) and closing (TCP y) axes, both world vectors."""
    z = vec(z_axis)
    z /= np.linalg.norm(z)
    y = vec(y_axis)
    y = y - (y @ z) * z
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    m = np.eye(4)
    m[:3, :3] = np.column_stack([x, y, z])
    m[:3, 3] = vec(pos)
    return m


def pose_error(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    c = (np.trace(a[:3, :3].T @ b[:3, :3]) - 1.0) / 2.0
    return float(np.linalg.norm(a[:3, 3] - b[:3, 3])), float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


# --------------------------------------------------------------------------- motion


def ee(ctx: Any, arm_id: int) -> np.ndarray:
    return mat(ctx.tool("robot.get_ee_pose", arm_id=arm_id))


def waypoints(traj: Any) -> list:
    return [np.asarray(w.get("positions") if isinstance(w, dict) else w, dtype=np.float64)
            for w in (traj or {}).get("waypoints") or []]


def bounded(traj: Any, step: float) -> Any:
    wps = waypoints(traj)
    if len(wps) < 2 or step <= 0:
        return traj
    out = [wps[0]]
    for a, b in zip(wps[:-1], wps[1:]):
        n = max(1, int(np.ceil(np.max(np.abs(b - a)) / step)))
        out += [a + (b - a) * k / n for k in range(1, n + 1)]
    return {**traj, "waypoints": [{"positions": q.tolist()} for q in out]}


def plan(ctx: Any, kind: str, target: np.ndarray, arm_id: int, n: int = 20) -> dict:
    try:
        if kind == "joint":
            r = ctx.tool("motion.plan_joint", pose=pose(target), arm_id=arm_id, orientation="lock",
                         num_waypoints=int(n))
        else:
            r = ctx.tool("motion.plan_linear", end=pose(target), arm_id=arm_id, orientation="lock",
                         num_waypoints=int(n))
    except Exception as exc:  # a refusal is a pose this arm cannot take
        return {"planned": False, "reason": str(exc)[:160]}
    return r if isinstance(r, dict) else {"planned": False, "reason": "no plan"}


def plan_ok(p: dict, max_pos: float = 0.004, max_deg: float = 3.0) -> bool:
    if not p.get("planned", True) or not p.get("trajectory"):
        return False
    perr = float(p.get("position_error_m", 0.0) or 0.0)
    rerr = float(np.degrees(float(p.get("rotation_error_rad", 0.0) or 0.0)))
    return perr <= max_pos and rerr <= max_deg


def wait_still(ctx: Any, arm_id: int, tol_m: float = 0.0004, tol_deg: float = 0.2, chunk: int = 2,
               max_steps: int = 30) -> int:
    prev = ee(ctx, arm_id)
    waited = 0
    while waited < max_steps:
        ctx.tool("robot.wait_steps", steps=int(chunk))
        waited += int(chunk)
        cur = ee(ctx, arm_id)
        dp, da = pose_error(prev, cur)
        if dp < tol_m and da < tol_deg:
            return waited
        prev = cur
    return waited


def execute(ctx: Any, p: dict, arm_id: int, step: float, tol: float = 0.02, per_wp: int = 3) -> dict:
    """Stream the bounded joint path; each waypoint gets a small step budget (no long convergence waits).

    The path is bounded from the arm's current joints, so a first waypoint away from them is not a jump."""
    traj = p.get("trajectory")
    wps = waypoints(traj)
    try:
        q = np.asarray(ctx.tool("robot.forward_kinematics", arm_id=arm_id)["joint_config"], dtype=np.float64)
        if wps and q.shape == wps[0].shape and np.max(np.abs(q - wps[0])) > max(step, 0.05):
            traj = {**traj, "waypoints": [{"positions": q.tolist()}] + list(traj["waypoints"])}
    except Exception:  # noqa: BLE001
        pass
    return ctx.tool("robot.execute_trajectory", trajectory=bounded(traj, step), arm_id=arm_id,
                    tolerance=float(tol), max_steps_per_waypoint=int(per_wp))


def move(ctx: Any, target: np.ndarray, arm_id: int, kind: str = "joint", step: float = 0.035,
         n: int = 20, max_pos: float = 0.004, max_deg: float = 3.0, settle: bool = True,
         tol: float = 0.02) -> tuple[bool, str]:
    """Plan (joint or straight line, orientation locked) and execute; False with a reason when unreachable."""
    p = plan(ctx, kind, target, arm_id, n)
    if not plan_ok(p, max_pos, max_deg):
        if kind == "linear":  # a line the solver cannot hold: fall back to a joint move of the same goal
            p = plan(ctx, "joint", target, arm_id, n)
        if not plan_ok(p, max_pos, max_deg):
            return False, (f"{kind} plan refused: {p.get('reason', '')} pos_err="
                           f"{float(p.get('position_error_m', 0) or 0) * 1000:.1f}mm rot_err="
                           f"{np.degrees(float(p.get('rotation_error_rad', 0) or 0)):.1f}deg")
    import time as _t
    _t0 = _t.time()
    r = execute(ctx, p, arm_id, step, tol=tol)
    _dt = _t.time() - _t0
    w = wait_still(ctx, arm_id) if settle else 0
    import logging
    logging.getLogger("gaplib").info("move", extra={"data": {"kind": kind, "arm": arm_id, "wait": w, "dt": round(_dt, 3), "nwp": len(waypoints(bounded(p.get("trajectory"), step))), "q0": [round(float(x), 2) for x in waypoints(p.get("trajectory"))[0]], "q1": [round(float(x), 2) for x in waypoints(p.get("trajectory"))[-1]], "exec": {k: v for k, v in (r or {}).items() if k not in ("trajectory", "waypoints", "positions")} if isinstance(r, dict) else str(r)[:200]}})
    return True, ""


# --------------------------------------------------------------------------- cameras


def camera(observation: Any, name: str) -> dict | None:
    cams = (observation or {}).get("cameras") or []
    if isinstance(cams, dict):
        cams = [dict(v, name=k) for k, v in cams.items()]
    return next((c for c in cams if c.get("name") == name), None)


def cam_matrix(cam: dict) -> np.ndarray:
    if cam.get("pose_mat") is not None:
        return np.asarray(cam["pose_mat"], dtype=np.float64)
    return mat(cam["pose"])


def arm_ee(observation: Any, arm_id: int) -> np.ndarray | None:
    arms = (observation or {}).get("arms") or []
    for i, a in enumerate(arms):
        if int(a.get("arm_id", i)) == int(arm_id) and a.get("ee_pose") is not None:
            return mat(a["ee_pose"])
    return None


def world_points(cam: dict) -> tuple[np.ndarray, np.ndarray]:
    depth = np.asarray(cam["depth"], dtype=np.float64)
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0)
    z = np.where(valid, depth, 0.0)
    c = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], axis=-1)
    m = cam_matrix(cam)
    return c @ m[:3, :3].T + m[:3, 3], valid


def project(cam: dict, point: Any) -> tuple[np.ndarray, float]:
    m = cam_matrix(cam)
    p = m[:3, :3].T @ (vec(point) - m[:3, 3])
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    if p[2] <= 1e-6:
        return np.array([np.nan, np.nan]), float(p[2])
    return np.array([k[0, 0] * p[0] / p[2] + k[0, 2], k[1, 1] * p[1] / p[2] + k[1, 2]]), float(p[2])


def fit_plane(points: np.ndarray, up: np.ndarray = np.array([0.0, 0.0, 1.0]),
              inlier_m: float = 0.003) -> tuple[np.ndarray, np.ndarray] | None:
    """Lowest strong height peak, then trimmed SVD (perceiving-support-surfaces' fit)."""
    if len(points) < 50:
        return None
    h = points @ up
    lo, hi = np.percentile(h, 0.5), np.percentile(h, 99.5)
    if hi - lo < 0.002:
        seed = float(np.median(h))
    else:
        counts, edges = np.histogram(h, bins=max(3, int((hi - lo) / 0.002)), range=(lo, hi))
        smooth = uniform_filter1d(counts.astype(float), 3)
        i = int(np.nonzero(smooth >= 0.3 * smooth.max())[0][0])
        while i + 1 < len(smooth) and smooth[i + 1] >= smooth[i]:
            i += 1
        seed = 0.5 * (edges[i] + edges[i + 1])
    sel = np.abs(h - seed) < 0.012
    p0, n = None, up
    for _ in range(8):
        if sel.sum() < 30:
            return None
        p0 = points[sel].mean(axis=0)
        _, _, vt = np.linalg.svd(points[sel] - p0, full_matrices=False)
        n = vt[2] if vt[2] @ up > 0 else -vt[2]
        r = (points - p0) @ n
        new = np.abs(r) < max(inlier_m, 2.5 * 1.4826 * np.median(np.abs(r[sel])))
        if np.array_equal(new, sel):
            break
        sel = new
    return p0, n


def circle_fit(xy: np.ndarray) -> tuple[np.ndarray, float]:
    """Algebraic (Kasa) circle fit."""
    a = np.column_stack([2 * xy[:, 0], 2 * xy[:, 1], np.ones(len(xy))])
    b = (xy ** 2).sum(axis=1)
    sol, *_ = np.linalg.lstsq(a, b, rcond=None)
    c = sol[:2]
    r = float(np.sqrt(max(sol[2] + c @ c, 1e-12)))
    return c, r


def find_ring(cam: dict, region: tuple, plane: tuple | None = None, near: Any = None,
              near_radius: float = 0.0) -> dict:
    """Find the tape ring by height above the support plane and fit its circle on the top face.

    region = (xmin, xmax, ymin, ymax) world search box. Returns dict with route found/not_found.
    """
    W, valid = world_points(cam)
    xmin, xmax, ymin, ymax = region
    inreg = valid & (W[..., 0] > xmin) & (W[..., 0] < xmax) & (W[..., 1] > ymin) & (W[..., 1] < ymax) \
        & (W[..., 2] < 0.12)
    if plane is None:
        pts = W[inreg][::3]
        fit = fit_plane(pts)
        if fit is None:
            return {"route": "not_found", "evidence": "no support plane"}
        p0, n = fit
    else:
        p0, n = vec(plane[0]), vec(plane[1])
    h = np.where(inreg, (W - p0) @ n, np.nan)
    band = inreg & (h > 0.008) & (h < 0.045)
    if near is not None and near_radius > 0:
        d = W[..., :2] - vec(near)[:2]
        band &= np.linalg.norm(d, axis=-1) < near_radius
    lab, nl = label(band, structure=np.ones((3, 3), dtype=bool))
    best = None
    for i in range(1, nl + 1):
        m = lab == i
        cnt = int(m.sum())
        if cnt < 40:
            continue
        P = W[m]
        ext = np.percentile(P[:, :2], 98, axis=0) - np.percentile(P[:, :2], 2, axis=0)
        if ext.max() > 0.14 or ext.max() < 0.04:
            continue
        if best is None or cnt > best[0]:
            best = (cnt, m)
    if best is None:
        return {"route": "not_found", "evidence": f"no ring-sized blob among {nl} height blobs"}
    m = best[1]
    P = W[m]
    hh = h[m]
    top = float(np.percentile(hh, 97))
    tp = P[hh > top - 0.005]
    if len(tp) < 30:
        tp = P
    c, r = circle_fit(tp[:, :2])
    for _ in range(3):
        rr = np.linalg.norm(tp[:, :2] - c, axis=1)
        keep = (rr > 0.025) & (rr < 0.056)
        if keep.sum() < 30:
            break
        c, r = circle_fit(tp[keep][:, :2])
    rr = np.linalg.norm(tp[:, :2] - c, axis=1)
    ro = float(np.percentile(rr, 97))
    ri = float(np.percentile(rr, 3))
    # centre on the plane under the circle
    cz = float(p0[2] - (n[0] * (c[0] - p0[0]) + n[1] * (c[1] - p0[1])) / n[2])
    return {"route": "found", "center": [float(c[0]), float(c[1]), cz], "r_out": ro, "r_in": ri,
            "r_fit": r, "height": top, "n_top": int(len(tp)), "plane_point": p0.tolist(),
            "plane_normal": n.tolist(),
            "evidence": f"ring at ({c[0]:.3f},{c[1]:.3f}) r_out {ro * 1000:.1f} r_in {ri * 1000:.1f} "
                        f"h {top * 1000:.1f} mm, {len(tp)} top px"}


def find_drawer(cam: dict, region: tuple = (0.28, 0.90, -0.80, -0.28)) -> dict:
    """Locate the box housing top, the open top drawer's floor and its front panel from depth.

    Housing top = the largest flat high region (thin drawer walls removed by an opening);
    front panel = the nearest (min-x) high-enough points in front of the housing on the box's centre line.
    """
    from scipy.ndimage import binary_opening as _open

    W, valid = world_points(cam)
    xmin, xmax, ymin, ymax = region
    sel = valid & (W[..., 0] > xmin) & (W[..., 0] < xmax) & (W[..., 1] > ymin) & (W[..., 1] < ymax) \
        & (W[..., 2] < 0.35)
    P = W[sel]
    if len(P) < 500:
        return {"route": "not_found", "evidence": f"only {len(P)} depth points in the box region"}
    fit = fit_plane(P[::3])
    if fit is None:
        return {"route": "not_found", "evidence": "no table plane"}
    p0, n = fit
    h = (P - p0) @ n
    res = 0.004
    hi = P[h > 0.12]
    if len(hi) < 200:
        return {"route": "not_found", "evidence": "no high points (box housing) in view"}
    ix = np.floor((hi[:, 0] - xmin) / res).astype(int)
    iy = np.floor((hi[:, 1] - ymin) / res).astype(int)
    nx, ny = int((xmax - xmin) / res) + 1, int((ymax - ymin) / res) + 1
    occ = np.zeros((nx, ny), bool)
    occ[ix, iy] = True
    from scipy.ndimage import binary_closing as _close
    occ = _close(occ, iterations=1)
    occ_o = _open(occ, structure=np.ones((7, 7), bool))
    lab, nl = label(occ_o)
    if nl == 0:
        return {"route": "not_found", "evidence": "no wide flat top"}
    sizes = [(lab == i).sum() for i in range(1, nl + 1)]
    k = int(np.argmax(sizes)) + 1
    top_cells = lab == k
    in_top = top_cells[ix, iy]
    T = hi[in_top]
    th = (T - p0) @ n
    top_h = float(np.median(th))
    # housing front edge line: per y-row of the top region, its min x
    by_lo, by_hi = np.percentile(T[:, 1], 1), np.percentile(T[:, 1], 99)
    box_y = 0.5 * (by_lo + by_hi)
    rows = []
    for yy in np.arange(by_lo + 0.02, by_hi - 0.02, 0.008):
        s = np.abs(T[:, 1] - yy) < 0.004
        if s.sum() > 5:
            rows.append((yy, float(np.percentile(T[s, 0], 2))))
    if len(rows) < 4:
        return {"route": "not_found", "evidence": "housing front edge not seen"}
    rows = np.array(rows)
    A = np.column_stack([rows[:, 0], np.ones(len(rows))])
    coef, *_ = np.linalg.lstsq(A, rows[:, 1], rcond=None)
    for _ in range(2):
        r = rows[:, 1] - A @ coef
        keep = np.abs(r) < max(0.003, 2.5 * np.median(np.abs(r)))
        coef, *_ = np.linalg.lstsq(A[keep], rows[keep, 1], rcond=None)
    slope = float(coef[0])                      # dx/dy of the front edge
    hf_x = float(coef[0] * box_y + coef[1])    # housing front x on the box centre line
    yaw = float(np.arctan(-slope))              # box yaw (front normal rotated from -x)
    # inward axis (into the box), along the drawer slide
    inward = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    side = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    # front-edge centre: the point of the front edge line on the housing top's own centre line (along
    # its side axis), not at the top's world-y centre -- with the box yawed those differ by depth*sin(yaw)
    ts = T[:, :2] @ side[:2]
    mid_s = 0.5 * (np.percentile(ts, 1) + np.percentile(ts, 99))
    cy, sy = float(np.cos(yaw)), float(np.sin(yaw))
    # point (slope*y + b, y) with side coordinate mid_s: -sy*(slope*y + b) + cy*y = mid_s
    fy = float((mid_s + sy * coef[1]) / (cy - sy * slope))
    box_y_world = box_y
    box_y = fy
    hf_x = float(slope * fy + coef[1])
    origin = np.array([hf_x, box_y, 0.0])
    rel = P[:, :2] - origin[:2]
    s_in = rel @ inward[:2]
    s_side = rel @ side[:2]
    # drawer floor: inside the exposed drawer, near the centre line
    fl = (s_in < -0.015) & (s_in > -0.12) & (np.abs(s_side) < 0.04) & (h > 0.04) & (h < top_h - 0.03)
    if fl.sum() < 30:
        return {"route": "not_found", "evidence": "drawer floor not seen"}
    floor_h = float(np.percentile(h[fl], 30))
    # front panel: points standing above the floor level, in front of the floor, near the centre line
    fp = (s_in < -0.06) & (s_in > -0.26) & (np.abs(s_side) < 0.05) & (h > floor_h - 0.03) & (h < top_h - 0.005)
    if fp.sum() < 20:
        return {"route": "not_found", "evidence": "drawer front panel not seen"}
    front_s = float(np.percentile(s_in[fp], 3))
    near_front = fp & (s_in < front_s + 0.02)
    panel_top_h = float(np.percentile(h[near_front], 97))
    # side walls: high thin points beside the drawer (inside the box width, in front of the housing)
    sw = (s_in < -0.02) & (s_in > front_s + 0.02) & (h > floor_h + 0.03) & (h < top_h + 0.01)
    wall_l = wall_r = None
    if sw.sum() > 20:
        ss = s_side[sw]
        pos, neg = ss[ss > 0.03], ss[ss < -0.03]
        if len(pos) > 5:
            wall_l = float(np.percentile(pos, 10))
        if len(neg) > 5:
            wall_r = float(np.percentile(neg, 90))
        wall_top_h = float(np.percentile(h[sw], 90))
    else:
        wall_top_h = top_h - 0.01

    def z_at(x, y, hh):
        return float(p0[2] + hh / n[2] - (n[0] * (x - p0[0]) + n[1] * (y - p0[1])) / n[2])

    front_pt = origin + front_s * inward
    return {
        "route": "found",
        "box_y": box_y, "box_y_top_world": box_y_world, "top_side_width": float(np.percentile(ts, 99) - np.percentile(ts, 1)), "yaw": yaw, "inward": inward.tolist(), "side": side.tolist(),
        "housing_front_x": hf_x, "housing_top_z": z_at(hf_x, box_y, top_h), "housing_top_h": top_h,
        "front_x": float(front_pt[0]), "front_y": float(front_pt[1]), "front_s": front_s,
        "opening_m": -front_s,
        "floor_z": z_at(hf_x - 0.06, box_y, floor_h), "floor_h": floor_h,
        "panel_top_z": z_at(front_pt[0], front_pt[1], panel_top_h),
        "wall_top_z": z_at(hf_x - 0.06, box_y, wall_top_h),
        "wall_l": wall_l, "wall_r": wall_r,
        "plane_point": p0.tolist(), "plane_normal": n.tolist(),
        "evidence": (f"housing front x {hf_x:.3f} (yaw {np.degrees(yaw):.1f} deg), box y {box_y:.3f}, top h "
                     f"{top_h * 1000:.0f} mm, floor h {floor_h * 1000:.0f} mm, front panel {-front_s * 1000:.0f} mm "
                     f"out (top h {panel_top_h * 1000:.0f}), walls {wall_l} / {wall_r}"),
    }


def stream_two(ctx: Any, plans: dict, step: float, tol: float = 0.02, settle_steps: int = 2) -> str:
    """Advance two arms together along their bounded joint paths (robot.stream_dual), in lockstep.

    plans: {arm_id: plan dict}. Falls back to executing one after the other if the dual stream is refused.
    """
    tracks = {}
    for arm, p in plans.items():
        wps = waypoints(bounded(p.get("trajectory"), step))
        tracks[str(int(arm))] = [w.tolist() for w in wps]
    n = max(len(v) for v in tracks.values())
    for k, v in tracks.items():
        v += [v[-1]] * (n - len(v))
    try:
        ctx.tool("robot.stream_dual", tracks=tracks, tolerance=float(tol), settle_steps=int(settle_steps))
        return "dual"
    except Exception as exc:  # noqa: BLE001
        for arm, p in plans.items():
            execute(ctx, p, int(arm), step)
        return f"sequential ({str(exc)[:80]})"
