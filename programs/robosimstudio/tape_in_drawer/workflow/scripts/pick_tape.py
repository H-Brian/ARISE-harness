"""Pick the tape ring by pinching its wall (grasping-direct-ik / picking-objects-by-axis contract).

The ring (88-100 mm OD) is wider than the jaws (87 mm), so the hand pinches the wall: jaws open only a
little wider than the wall, the close axis radial, one jaw in the hole and one outside. The hand is pitched
(pitch about its close axis, 180 = straight down) so the ring stays flat in the jaws. Candidates (pitch,
heading, side of the ring) are ranked by how far the pinch point is from the arm's shoulder (the far side of
the reach stalls on the real arm and in sim); each is checked with the planner - stand-off reachable and a
straight orientation-locked line down from it - before anything moves. Arrival is judged from the hand's own
reading against the command; a miss backs off and tries the next candidate. The ring centre in the TCP frame
is returned so the placement can put the ring centre (not the TCP) over the drawer.
"""
from typing import Any, TypedDict
import logging
import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    center_in_tcp: list
    pitch_deg: float
    grasp_pose: dict
    gripper_after: float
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



def run(ctx: NodeContext, tape: dict, arm_id: int = 1, pitches_deg: Any = (150.0, 135.0),
        yaw_offsets_deg: Any = (0.0, -20.0, 20.0, -40.0, 40.0, 90.0, -90.0), grasp_h_m: float = 0.011,
        standoff_m: float = 0.07, jaw_width_m: float = 0.045, lift_m: float = 0.10, free_step: float = 0.05,
        approach_step: float = 0.02, reach_tol_m: float = 0.006, max_attempts: int = 3,
        min_open_fraction: float = 0.03, free_wp: int = 2, fine_wp: int = 4,
        close_settle: int = 20, lift_settle: bool = True, grip_ramp: int = 4,
        exec_tol: float = 0.02, sag_tol_m: float = 0.0025,
        max_corrections: int = 2, z_lo_m: float = -0.004, z_hi_m: float = 0.010) -> Output:
    global EXEC_TOL
    EXEC_TOL = float(exec_tol)
    c = np.array([tape["center"][0], tape["center"][1], 0.0])
    zt = float(tape["table_z"])
    od = float(tape.get("od", 0.094))
    rm = 0.5 * od - 0.0055                              # mid-wall radius (wall ~10 mm)
    home = ctx.tool("robot.describe_arm", arm_id=arm_id)["home_pose"]["position"]
    shoulder = np.array([0.0, float(home["y"]), 0.0])
    radial = np.degrees(np.arctan2(c[1] - shoulder[1], c[0] - shoulder[0]))
    cands = []
    for pi, pitch in enumerate(pitches_deg):
        for oi, off in enumerate(yaw_offsets_deg):
            yaw = radial + off
            for side in (1.0, -1.0):
                ax = np.array([-np.sin(np.radians(yaw)), np.cos(np.radians(yaw)), 0.0])
                p = c + side * rm * ax
                p[2] = zt + grasp_h_m
                score = float(np.linalg.norm((p - shoulder)[:2])) + 0.01 * pi + 0.002 * oi
                cands.append((score, pitch, yaw, side, p))
    cands.sort(key=lambda t: t[0])
    tried, attempts = [], 0
    for score, pitch, yaw, side, p in cands:
        if attempts >= max_attempts:
            break
        G = _frame(p, yaw, pitch)
        S = G.copy()
        S[:3, 3] = p + np.array([0.0, 0.0, standoff_m])
        jp = _plan(ctx, "joint", S, arm_id, 20)
        if not _ok(jp):
            tried.append(f"p{pitch:.0f} y{yaw:.0f} s{side:+.0f}: stand-off unreachable")
            continue
        lp = _plan(ctx, "linear", G, arm_id, 12, start=S)
        if not _ok(lp):
            tried.append(f"p{pitch:.0f} y{yaw:.0f} s{side:+.0f}: no straight line down")
            continue
        attempts += 1
        ctx.tool("robot.set_grip", arm_id=arm_id, width_m=float(jaw_width_m), settle_steps=2, ramp_steps=int(grip_ramp))
        _exec(ctx, jp, arm_id, free_step, free_wp)
        _settle(ctx, arm_id)
        lp = _plan(ctx, "linear", G, arm_id, 12)
        if not _ok(lp):
            tried.append(f"p{pitch:.0f} y{yaw:.0f}: line lost after arriving")
            continue
        _exec(ctx, lp, arm_id, approach_step, fine_wp)
        got = _settle(ctx, arm_id)
        dp, da = _err(got, G)
        def _herr(a):
            e = a[:3, 3] - G[:3, 3]
            return float(np.hypot(e[0], e[1])), float(e[2])
        cmd = G.copy()
        n_corr = 0
        dh, dz = _herr(got)
        while dh > sag_tol_m and dh < 0.02 and n_corr < max_corrections:
            cmd[:2, 3] = cmd[:2, 3] + (G[:2, 3] - got[:2, 3])
            cp = _plan(ctx, "linear", cmd, arm_id, 4)
            if not _ok(cp, 0.004, 4.0):
                break
            _exec(ctx, cp, arm_id, approach_step, fine_wp)
            got = _settle(ctx, arm_id)
            dh, dz = _herr(got)
            n_corr += 1
        dp, da = _err(got, G)
        if dh > reach_tol_m or not (z_lo_m <= dz <= z_hi_m):
            ev = (got[:3, 3] - G[:3, 3]) * 1000
            tried.append(f"p{pitch:.0f} y{yaw:.0f} s{side:+.0f}: came to rest {dp*1000:.0f} mm off ({ev[0]:+.0f},{ev[1]:+.0f},{ev[2]:+.0f})")
            bp = _plan(ctx, "linear", S, arm_id, 8)
            if _ok(bp, 0.01, 8.0):
                _exec(ctx, bp, arm_id, free_step, free_wp)
            continue
        ctx.tool("robot.close_gripper", arm_id=arm_id, settle_steps=int(close_settle))
        up = got.copy()
        up[:3, :3] = G[:3, :3]
        up[2, 3] += lift_m
        lp2 = _plan(ctx, "linear", up, arm_id, 10)
        if not _ok(lp2, 0.006, 5.0):
            lp2 = _plan(ctx, "joint", up, arm_id, 10)
        _exec(ctx, lp2, arm_id, approach_step * 2, fine_wp)
        if lift_settle:
            _settle(ctx, arm_id)
        frac = _grip(ctx, arm_id)
        centre_tcp = (got[:3, :3].T @ (np.array([c[0], c[1], zt + 0.5 * float(tape.get("top_h", 0.024))]) - got[:3, 3])).tolist()
        log.info("pick", extra={"data": {"pitch": pitch, "yaw": yaw, "side": side, "reach_mm": dp * 1000, "reach_deg": da,
                                         "open_fraction": frac, "centre_tcp": centre_tcp, "tried": tried, "corrections": n_corr, "err_mm": ((got[:3, 3] - G[:3, 3]) * 1000).round(1).tolist()}})
        if frac <= min_open_fraction:
            ctx.tool("robot.open_gripper", arm_id=arm_id, settle_steps=5)
            return {"route": "missed", "center_in_tcp": centre_tcp, "pitch_deg": float(pitch), "grasp_pose": _pose(got),
                    "gripper_after": frac, "evidence": f"jaws closed on nothing (open fraction {frac:.3f}); " + "; ".join(tried)}
        return {"route": "grasped", "center_in_tcp": centre_tcp, "pitch_deg": float(pitch), "grasp_pose": _pose(got),
                "gripper_after": frac,
                "evidence": f"pitch {pitch:.0f} yaw {yaw:.0f} side {side:+.0f}, reached {dp*1000:.1f} mm/{da:.1f} deg, open fraction {frac:.3f}"}
    return {"route": "unreachable", "center_in_tcp": [], "pitch_deg": 0.0, "grasp_pose": {}, "gripper_after": -1.0,
            "evidence": "; ".join(tried)}
