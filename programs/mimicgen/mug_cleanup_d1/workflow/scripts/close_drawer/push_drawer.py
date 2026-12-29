"""Close the drawer by pushing its front from inside the handle gap: the closed fingers drop between
the handle bar and the drawer front (where the hook opened it), then drive straight back along the
cabinet's inward axis a little past the closed position; the cabinet stops the drawer and the
servo's bounded force holds it. Working from the gap rather than in front of the bar keeps the hand
7 cm farther from the arm's base, where a drawer turned toward the arm otherwise folds the elbow
onto its stop."""

import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)

# ---- shared motion helpers (copied verbatim into each motion script) ----
TCP_D = 0.107   # grip site lies 0.107 m along the hand's approach (z) axis from the reported ee pose
JAW_FIX_DEG = 90.0   # measured: on this hand the fingers separate 90 deg from grasp_frame's close_axis_world


def _q(rot):
    return Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]])


def _qd(r):
    x, y, z, w = r.as_quat()
    return {"x": float(x), "y": float(y), "z": float(z), "w": float(w)}


def _tcp_now(ctx):
    pose = ctx.tool("robot.get_ee_pose")["pose"]
    p = np.array([pose["position"][k] for k in "xyz"], dtype=float)
    return p + _q(pose["rotation"]).apply([0.0, 0.0, TCP_D]), pose["rotation"]


def _move_tcp(ctx, p_tcp, rot, tol=0.004, tries=3, settle=2):
    """Straight-line move of the grip site to p_tcp with hand rotation rot; re-issue until within tol."""
    p_tcp = np.asarray(p_tcp, dtype=float)
    ee = p_tcp - _q(rot).apply([0.0, 0.0, TCP_D])
    err = 1.0
    for _ in range(max(1, tries)):
        try:
            ctx.tool("robot.go_to_pose_cartesian", pose={
                "position": {"x": float(ee[0]), "y": float(ee[1]), "z": float(ee[2])}, "rotation": rot})
        except Exception as exc:  # a stalled servo (contact, joint stop) - measure where we got to instead
            log.info("move stalled", extra={"data": {"target": p_tcp.tolist(), "error": str(exc)[:300]}})
        if settle > 0:
            ctx.tool("robot.wait_steps", steps=int(settle))
        cur, cr = _tcp_now(ctx)
        err = float(np.linalg.norm(cur - p_tcp))
        if err < tol:
            break
    try:
        js = ctx.tool("robot.get_joint_state")["joints"]
        q = [float(j["position"]) for j in js]
        x_axis = _q(cr).apply([1.0, 0.0, 0.0])
        log.info("arm", extra={"data": {"q1": q[0], "q7": q[6], "yaw_deg": float(np.degrees(np.arctan2(x_axis[1], x_axis[0]))),
                                        "az_deg": float(np.degrees(np.arctan2(cur[1], cur[0] + 0.0))), "err": err}})
    except Exception:  # noqa
        pass
    return err


def _jaw_width(ctx):
    """Jaw opening in metres from the two finger joints of the arm's proprio state."""
    obs = ctx.tool("robot.get_observation")
    ps = np.asarray(obs["arms"][0]["proprio_state"], dtype=float).ravel()
    return float(ps[-2] - ps[-1])


Q7_OFFSET = -0.73   # measured on this arm: joint7 ~ -0.73 - hand_yaw + tcp_azimuth (rad, mod 2pi), IQR +-0.1


def _yaw(rot):
    x = _q(rot).apply([1.0, 0.0, 0.0])
    return float(np.arctan2(x[1], x[0]))


def _q7_pred(rot, p_tcp):
    v = Q7_OFFSET - _yaw(rot) + float(np.arctan2(p_tcp[1], p_tcp[0]))
    return float((v + np.pi) % (2 * np.pi) - np.pi)


def _pick_rot(ctx, cands, p_tcp, future=None, turn_w=0.25):
    """Of equivalent wrist rotations pick the one keeping the predicted joint 7 central (now and at
    an optional future TCP position) with the least turn from the current wrist."""
    _, cur = _tcp_now(ctx)
    best = None
    for rot in cands:
        q7s = [_q7_pred(rot, p_tcp)] + ([_q7_pred(rot, future)] if future is not None else [])
        turn = (_q(rot) * _q(cur).inv()).magnitude()
        score = max(abs(v) for v in q7s) + turn_w * turn
        if best is None or score < best[0]:
            best = (score, rot, q7s, turn)
    log.info("wrist", extra={"data": {"q7_pred": best[2], "turn_rad": float(best[3])}})
    return best[1]


def _down_rot(ctx, heading_deg, p_tcp, future=None):
    """Top-down hand rotation whose jaws close along the given world heading; of the two equivalent
    ones (heading, heading+180) the one that keeps joint 7 central."""
    cands, hs = [], []
    for h in (heading_deg, heading_deg + 180.0):
        h = (h + 180.0) % 360.0 - 180.0
        cands.append(ctx.tool("robot.grasp_frame", approach={"x": 0.0, "y": 0.0, "z": -1.0},
                              close_heading_deg=float(h + JAW_FIX_DEG))["rotation"])
        hs.append(h)
    rot = _pick_rot(ctx, cands, p_tcp, future)
    return rot, hs[cands.index(rot)]

def _debug_snap(ctx, tag):
    """Debug snapshots are off."""

# ---- end helpers ----


class Output(TypedDict):
    pushed_m: float


FACE_FROM_BAR = 0.055   # drawer front face lies 55 mm behind the handle bar's axis (model geometry)


def run(ctx: NodeContext, drawer: dict, bar_open: list, gap_m: float = 0.032, finger_half_m: float = 0.011,
        overshoot_m: float = 0.008, dz: float = -0.008, travel_clear: float = 0.03) -> Output:
    f = np.array([drawer["front"][0], drawer["front"][1], 0.0])
    bo = np.asarray(bar_open, dtype=float)
    b0 = np.asarray(drawer["bar"], dtype=float)
    cur, rot0 = _tcp_now(ctx)
    ctx.tool("robot.close_gripper", settle_steps=1)      # keeps closing during the travel
    pre = bo - f * gap_m + np.array([0.0, 0.0, dz])
    # closed fingers fit the gap in any yaw: quarter turns are all candidates
    cands = [rot0] + [_qd(_q(rot0) * Rotation.from_euler("z", a, degrees=True)) for a in (90, -90, 180)]
    rot = _pick_rot(ctx, cands, pre, turn_w=0.6)
    travel_z = max(float(drawer["top_z"]) + travel_clear, float(pre[2]) + 0.04)
    _move_tcp(ctx, np.array([pre[0], pre[1], travel_z]), rot, tol=0.008, tries=2, settle=0)
    jw = _jaw_width(ctx)
    if jw > 0.012:
        ctx.tool("robot.close_gripper", settle_steps=10)
        log.info("jaw reclosed", extra={"data": {"jaw_before": jw}})
    e = _move_tcp(ctx, pre, rot, tol=0.005, tries=2)
    if e > 0.015:
        raise RuntimeError(f"push: could not reach the handle gap ({e * 1000:.1f} mm off)")
    start, _ = _tcp_now(ctx)
    goal = b0 - f * (FACE_FROM_BAR - finger_half_m + overshoot_m) + np.array([0.0, 0.0, dz])
    _move_tcp(ctx, goal, rot, tol=0.004, tries=1, settle=0)
    end, _ = _tcp_now(ctx)
    pushed = float((start - end) @ f)
    log.info("push", extra={"data": {"pre_err": e, "pushed_m": pushed, "short_of_goal_m": float((end - goal) @ f)}})
    return {"pushed_m": pushed}
