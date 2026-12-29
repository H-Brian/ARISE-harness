"""Carry the held ring over the open drawer and release it inside (transporting-objects contract:
lift, carry high, straight descent into the walled container, open, straight retract).

The drop point is where the ring CENTRE should be: midway along the drawer's exposed interior (between the
inside of the front panel and the housing front) and on the drawer's centre line, all measured by the survey.
The TCP target is derived from the ring centre measured in the TCP frame at the grasp; the hand keeps the
grasp's pitch (only the heading about world z changes) so the ring stays flat.
"""
from typing import Any, TypedDict
import logging
import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    drop_center: list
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



def run(ctx: NodeContext, drawer: dict, center_in_tcp: list, tape: dict, arm_id: int = 1,
        pitch_deg: float = 150.0, yaws_deg: Any = (0.0, 20.0, -20.0, 40.0, -40.0), front_panel_m: float = 0.012,
        x_bias_m: float = 0.0, release_clear_m: float = 0.012, carry_z: float = 0.26, free_step: float = 0.05,
        approach_step: float = 0.025, free_wp: int = 2, fine_wp: int = 3,
        open_settle: int = 12, lift_m: float = 0.08, exec_tol: float = 0.02) -> Output:
    global EXEC_TOL
    EXEC_TOL = float(exec_tol)
    xf, xh = float(drawer["x_front"]), float(drawer["x_housing"])
    target = np.array([0.5 * (xf + front_panel_m + xh) + x_bias_m, float(drawer["y_center"]),
                       float(drawer["rim_z"]) + release_clear_m + 0.5 * float(tape.get("top_h", 0.024))])
    ct = np.asarray(center_in_tcp, dtype=np.float64)
    tried = []
    for yaw in yaws_deg:
        D = _frame(np.zeros(3), yaw, pitch_deg)
        D[:3, 3] = target - D[:3, :3] @ ct
        A = D.copy()
        A[2, 3] = max(carry_z, D[2, 3] + 0.06)
        jp = _plan(ctx, "joint", A, arm_id, 25)
        if not _ok(jp):
            tried.append(f"yaw {yaw:.0f}: above-drop unreachable")
            continue
        lp_ok = True
        _exec(ctx, jp, arm_id, free_step, free_wp)
        _settle(ctx, arm_id)
        lp = _plan(ctx, "linear", D, arm_id, 15)
        if not _ok(lp):
            tried.append(f"yaw {yaw:.0f}: no straight descent")
            continue
        _exec(ctx, lp, arm_id, approach_step, fine_wp)
        got = _settle(ctx, arm_id)
        dp, da = _err(got, D)
        ctx.tool("robot.open_gripper", arm_id=arm_id, settle_steps=int(open_settle))
        up = got.copy()
        up[2, 3] += lift_m
        up[:3, :3] = D[:3, :3]
        rp = _plan(ctx, "linear", up, arm_id, 10)
        if _ok(rp, 0.006, 5.0):
            _exec(ctx, rp, arm_id, free_step, free_wp)
        log.info("place", extra={"data": {"yaw": yaw, "target": target.tolist(), "reach_mm": dp * 1000, "reach_deg": da}})
        return {"route": "released", "drop_center": target.tolist(),
                "evidence": f"released at yaw {yaw:.0f}, ring centre target {target.round(3).tolist()}, hand {dp*1000:.1f} mm off"}
    return {"route": "unreachable", "drop_center": target.tolist(), "evidence": "; ".join(tried)}
