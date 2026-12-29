"""Shared geometry + motion helpers for the scissor-hang graph (vision only)."""
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation


def vec(v: Any) -> np.ndarray:
    if isinstance(v, dict):
        return np.array([v["x"], v["y"], v["z"]], dtype=np.float64)
    return np.asarray(v, dtype=np.float64).reshape(3)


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
    return {"position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])},
            "rotation": {"w": float(w), "x": float(x), "y": float(y), "z": float(z)}}


def frame_from_axes(x_axis, z_axis, pos) -> np.ndarray:
    z = np.asarray(z_axis, float); z = z / np.linalg.norm(z)
    x = np.asarray(x_axis, float); x = x - (x @ z) * z; x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    m = np.eye(4); m[:3, 0] = x; m[:3, 1] = y; m[:3, 2] = z; m[:3, 3] = pos
    return m


def camera(observation: Any, name: str) -> dict | None:
    cams = (observation or {}).get("cameras") or []
    if isinstance(cams, dict):
        cams = [dict(v, name=k) for k, v in cams.items()]
    return next((c for c in cams if c.get("name") == name), None)


def cam_matrix(cam: dict) -> np.ndarray:
    if cam.get("pose_mat") is not None:
        return np.asarray(cam["pose_mat"], dtype=np.float64)
    return mat(cam["pose"])


def world_points(cam: dict) -> tuple[np.ndarray, np.ndarray]:
    depth = np.asarray(cam["depth"], dtype=np.float64)
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0)
    z = np.where(valid, depth, 0.0)
    pc = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], axis=-1)
    m = cam_matrix(cam)
    return pc @ m[:3, :3].T + m[:3, 3], valid


def fit_plane(points: np.ndarray, normal_hint, tol: float = 0.002, iters: int = 200,
              min_cos: float = 0.9, seed: int = 0):
    """RANSAC plane with normal near normal_hint, refined by SVD. Returns (p0, n) or None."""
    hint = np.asarray(normal_hint, float); hint /= np.linalg.norm(hint)
    if len(points) < 30:
        return None
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        s = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n /= nn
        if abs(n @ hint) < min_cos:
            continue
        k = int((np.abs((points - s[0]) @ n) < tol).sum())
        if best is None or k > best[0]:
            best = (k, s[0], n)
    if best is None:
        return None
    _, p0, n = best
    for _ in range(3):
        sel = np.abs((points - p0) @ n) < tol
        if sel.sum() < 10:
            break
        p0 = points[sel].mean(0)
        _, _, vt = np.linalg.svd(points[sel] - p0, full_matrices=False)
        n = vt[2]
    if n @ hint < 0:
        n = -n
    return p0, n


# ----------------------------------------------------------------------------- motion
def waypoints(traj: Any) -> list:
    wps = (traj or {}).get("waypoints") or []
    return [np.asarray(w.get("positions") if isinstance(w, dict) else w, dtype=np.float64) for w in wps]


def bounded(traj: Any, max_step: float) -> dict:
    wps = waypoints(traj)
    if len(wps) < 2 or max_step <= 0:
        return traj
    out = [wps[0]]
    for a, b in zip(wps[:-1], wps[1:]):
        n = max(int(np.ceil(np.max(np.abs(b - a)) / max_step)), 1)
        for k in range(1, n + 1):
            out.append(a + (b - a) * k / n)
    return {**traj, "waypoints": [{"positions": q.tolist()} for q in out]}


def pose_error(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    dp = float(np.linalg.norm(a[:3, 3] - b[:3, 3]))
    c = (np.trace(a[:3, :3].T @ b[:3, :3]) - 1.0) / 2.0
    return dp, float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def move_joint(ctx: Any, target: np.ndarray, arm_id: int = 0, max_step: float = 0.03,
               waypoints_n: int = 30, tol_m: float = 0.006, tol_deg: float = 4.0, per_wp: int = 4) -> dict:
    """Joint-space move to a TCP pose with the orientation locked; returns planner report."""
    plan = ctx.tool("motion.plan_joint", pose=pose(target), arm_id=arm_id, orientation="lock",
                    num_waypoints=int(waypoints_n))
    plan = plan if isinstance(plan, dict) else {}
    perr = float(plan.get("position_error_m", 0.0) or 0.0)
    rerr = float(np.degrees(float(plan.get("rotation_error_rad", 0.0) or 0.0)))
    if not plan.get("planned", True) or perr > tol_m or rerr > tol_deg:
        raise RuntimeError(f"plan_joint unreachable: planned={plan.get('planned')} "
                           f"err={perr * 1000:.1f}mm/{rerr:.1f}deg reason={plan.get('reason', '')}")
    ctx.tool("robot.execute_trajectory", trajectory=bounded(plan.get("trajectory"), max_step), arm_id=arm_id,
             max_steps_per_waypoint=int(per_wp))
    return {"position_error_m": perr, "rotation_error_deg": rerr}


def move_linear(ctx: Any, target: np.ndarray, arm_id: int = 0, step_m: float = 0.004,
                max_step: float = 0.03, tol_m: float = 0.006, tol_deg: float = 4.0, per_wp: int = 3) -> dict:
    cur = mat(ctx.tool("robot.get_ee_pose", arm_id=arm_id))
    dist = float(np.linalg.norm(cur[:3, 3] - target[:3, 3]))
    n = max(int(np.ceil(dist / step_m)), 4)
    plan = ctx.tool("motion.plan_linear", end=pose(target), arm_id=arm_id, orientation="lock",
                    num_waypoints=n)
    plan = plan if isinstance(plan, dict) else {}
    perr = float(plan.get("position_error_m", 0.0) or 0.0)
    rerr = float(np.degrees(float(plan.get("rotation_error_rad", 0.0) or 0.0)))
    if not plan.get("planned", True) or perr > tol_m or rerr > tol_deg:
        raise RuntimeError(f"plan_linear unreachable: planned={plan.get('planned')} "
                           f"err={perr * 1000:.1f}mm/{rerr:.1f}deg reason={plan.get('reason', '')}")
    ctx.tool("robot.execute_trajectory", trajectory=bounded(plan.get("trajectory"), max_step), arm_id=arm_id,
             max_steps_per_waypoint=int(per_wp))
    return {"position_error_m": perr, "rotation_error_deg": rerr, "waypoints": n}


def settle(ctx: Any, arm_id: int = 0, chunk: int = 3, max_steps: int = 45,
           tol_m: float = 0.0004, tol_deg: float = 0.2) -> int:
    prev = mat(ctx.tool("robot.get_ee_pose", arm_id=arm_id))
    waited = 0
    while waited < max_steps:
        ctx.tool("robot.wait_steps", steps=int(chunk))
        waited += chunk
        cur = mat(ctx.tool("robot.get_ee_pose", arm_id=arm_id))
        dp, da = pose_error(prev, cur)
        prev = cur
        if dp < tol_m and da < tol_deg:
            break
    return waited
