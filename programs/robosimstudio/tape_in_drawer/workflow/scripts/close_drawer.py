"""Close the drawer by pushing its front panel straight in (a custom push; no registered skill pushes
fixtures). Jaws closed, the hand pitched nose-down so the fingertips meet the front panel below its rim;
come down in front of the panel, then a straight orientation-locked push along +x until the front reaches
the closed position measured from the housing front (plus a small overtravel), then back off.
"""
from typing import Any, TypedDict
import logging
import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    evidence: str


# ---- shared motion helpers (grasping-direct-ik / picking-objects-by-axis pattern) ----
def _vec(v):
    if isinstance(v, dict):
        return np.array([v["x"], v["y"], v["z"]], dtype=np.float64)
    return np.asarray(v, dtype=np.float64).reshape(3)


def _mat(pose):
    if isinstance(pose, dict) and "pose" in pose and "position" not in pose:
        pose = pose["pose"]
    q = pose["rotation"]
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()
    m[:3, 3] = _vec(pose["position"])
    return m


def _pose(m):
    x, y, z, w = Rotation.from_matrix(m[:3, :3]).as_quat()
    p = m[:3, 3]
    return {"position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])},
            "rotation": {"w": float(w), "x": float(x), "y": float(y), "z": float(z)}}


def _frame(pos, yaw_deg, pitch_deg):
    m = np.eye(4)
    m[:3, :3] = (Rotation.from_euler("z", yaw_deg, degrees=True) * Rotation.from_euler("y", pitch_deg, degrees=True)).as_matrix()
    m[:3, 3] = pos
    return m


def _err(a, b):
    c = (np.trace(a[:3, :3].T @ b[:3, :3]) - 1.0) / 2.0
    return float(np.linalg.norm(a[:3, 3] - b[:3, 3])), float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def _wps(traj):
    return [np.asarray(w.get("positions") if isinstance(w, dict) else w, dtype=np.float64)
            for w in (traj or {}).get("waypoints") or []]


def _bounded(traj, step):
    wps = _wps(traj)
    if len(wps) < 2 or step <= 0:
        return traj
    out = [wps[0]]
    for a, b in zip(wps[:-1], wps[1:]):
        n = max(1, int(np.ceil(np.max(np.abs(b - a)) / step)))
        out += [a + (b - a) * k / n for k in range(1, n + 1)]
    return {**traj, "waypoints": [{"positions": q.tolist()} for q in out]}


def _plan(ctx, kind, m, arm_id, n=20, start=None):
    try:
        if kind == "linear" and start is not None:
            return ctx.tool("motion.plan_linear", start=_pose(start), end=_pose(m), arm_id=arm_id, orientation="lock",
                            num_waypoints=int(n))
        if kind == "joint":
            return ctx.tool("motion.plan_joint", pose=_pose(m), arm_id=arm_id, orientation="lock", num_waypoints=int(n))
        return ctx.tool("motion.plan_linear", end=_pose(m), arm_id=arm_id, orientation="lock", num_waypoints=int(n))
    except Exception as exc:
        return {"planned": False, "reason": str(exc)[:160]}


def _ok(plan, max_pos=0.003, max_rot_deg=3.0):
    plan = plan if isinstance(plan, dict) else {}
    if not plan.get("planned", True) or not plan.get("trajectory"):
        return False
    return (float(plan.get("position_error_m", 0.0) or 0.0) <= max_pos
            and np.degrees(float(plan.get("rotation_error_rad", 0.0) or 0.0)) <= max_rot_deg)


EXEC_TOL = 0.02


def _exec(ctx, plan, arm_id, step, per_wp=3):
    ctx.tool("robot.execute_trajectory", trajectory=_bounded(plan.get("trajectory"), step), arm_id=arm_id,
             max_steps_per_waypoint=int(per_wp), tolerance=float(EXEC_TOL))


def _ee(ctx, arm_id):
    return _mat(ctx.tool("robot.get_ee_pose", arm_id=arm_id))


def _settle(ctx, arm_id, tol_m=0.0006, chunk=2, max_steps=30):
    prev = _ee(ctx, arm_id)
    waited = 0
    while waited < max_steps:
        ctx.tool("robot.wait_steps", steps=int(chunk))
        waited += chunk
        cur = _ee(ctx, arm_id)
        if _err(prev, cur)[0] < tol_m:
            return cur
        prev = cur
    return prev
# ---- end helpers ----


def _grip(ctx, arm_id):
    g = ctx.tool("robot.get_gripper", arm_id=arm_id)
    if isinstance(g, dict):
        for k in ("fraction", "open_fraction", "gripper_fraction", "value", "opening"):
            if k in g:
                return float(g[k])
        for v in g.values():
            if isinstance(v, (int, float)):
                return float(v)
        return -1.0
    return float(g)



def run(ctx: NodeContext, drawer: dict, arm_id: int = 1, pitch_deg: float = 110.0, below_rim_m: float = 0.035,
        standoff_m: float = 0.05, closed_offset_m: float = -0.0015, overtravel_m: float = 0.0, push_tol: float = 0.03,
        free_step: float = 0.05, push_step: float = 0.015, back_m: float = 0.04,
        free_wp: int = 2, push_wp: int = 3, above_m: float = 0.06, end_settle: int = 20,
        exec_tol: float = 0.02) -> Output:
    global EXEC_TOL
    EXEC_TOL = float(exec_tol)
    xf, xh, yc, rim = (float(drawer[k]) for k in ("x_front", "x_housing", "y_center", "rim_z"))
    z = rim - below_rim_m
    ctx.tool("robot.close_gripper", arm_id=arm_id, settle_steps=5)
    above = _frame(np.array([xf - standoff_m, yc, rim + above_m]), 0.0, pitch_deg)
    pre = _frame(np.array([xf - standoff_m, yc, z]), 0.0, pitch_deg)
    end = _frame(np.array([xh + closed_offset_m + overtravel_m, yc, z]), 0.0, pitch_deg)
    jp = _plan(ctx, "joint", above, arm_id, 25)
    if not _ok(jp):
        return {"route": "unreachable", "evidence": "pre-push pose above the drawer front unreachable"}
    _exec(ctx, jp, arm_id, free_step, free_wp)
    _settle(ctx, arm_id)
    dp = _plan(ctx, "linear", pre, arm_id, 10)
    if not _ok(dp):
        return {"route": "unreachable", "evidence": "no straight descent in front of the drawer"}
    _exec(ctx, dp, arm_id, free_step, free_wp)
    _settle(ctx, arm_id)
    pp = _plan(ctx, "linear", end, arm_id, 25)
    if not _ok(pp):
        return {"route": "unreachable", "evidence": "no straight push line to the closed position"}
    EXEC_TOL = float(push_tol)
    _exec(ctx, pp, arm_id, push_step, push_wp)
    EXEC_TOL = float(exec_tol)
    got = _settle(ctx, arm_id, max_steps=int(end_settle))
    reach = float(got[0, 3])
    back = got.copy()
    back[0, 3] -= back_m
    back[:3, :3] = end[:3, :3]
    bp = _plan(ctx, "linear", back, arm_id, 10)
    if _ok(bp, 0.006, 5.0):
        _exec(ctx, bp, arm_id, free_step, free_wp)
    log.info("push", extra={"data": {"x_front": xf, "x_housing": xh, "end_x": float(end[0, 3]), "reached_x": reach}})
    return {"route": "closed", "evidence": f"pushed front from {xf:.3f} to {reach:.3f} (target {end[0,3]:.3f})"}
