"""Top-down grasp across the mug's body: jaws close perpendicular to the handle so both fingers
land on the cylinder wall, a few cm below the rim, then lift clear of the cabinet."""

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
    rotation: dict
    bottom_below_tcp: float
    handle_in_hand: list
    grip: float
    handle_dir: list


def run(ctx: NodeContext, mug: dict, table_z: float, drawer: dict, grip_below_top: float = 0.012,
        approach_h: float = 0.08, carry_clear: float = 0.05, settle_close: int = 8, open_settle: int = 12,
        min_jaw: float = 0.03) -> Output:
    c = np.asarray(mug["center"], dtype=float)
    hd = mug.get("handle_dir")
    heading = float(np.degrees(np.arctan2(hd[1], hd[0]))) + 90.0 if hd else 0.0
    p = np.array([c[0], c[1], float(mug["top_z"]) - grip_below_top])
    bar = np.asarray(drawer["bar"], dtype=float)
    place_xy = bar - np.array([drawer["front"][0], drawer["front"][1], 0.0]) * 0.01   # ~where the mug goes
    rot, h = _down_rot(ctx, heading, p, future=place_xy)
    p[2] = max(p[2], float(table_z) + 0.018)
    if _jaw_width(ctx) < 0.075:
        ctx.tool("robot.open_gripper", settle_steps=1)     # finishes opening during the approach
    cur, _ = _tcp_now(ctx)
    # travel level at (or above) the current height, then descend: the servo saturates per axis, so a
    # single diagonal command drops first and drags the fingers along low (into the drawer handle)
    travel_z = max(float(cur[2]), float(p[2]) + approach_h)
    e1 = _move_tcp(ctx, np.array([p[0], p[1], travel_z]), rot, tol=0.01, tries=2)
    jw = _jaw_width(ctx)
    if jw < 0.076:
        ctx.tool("robot.open_gripper", settle_steps=int(open_settle))
        log.info("jaw reopened", extra={"data": {"jaw_before": jw, "jaw_after": _jaw_width(ctx)}})
    e2 = _move_tcp(ctx, p, rot, tol=0.004, tries=4, settle=3)
    ctx.tool("robot.close_gripper", settle_steps=int(settle_close))
    g = _jaw_width(ctx)
    log.info("grasp_mug", extra={"data": {"approach_err": e1, "err": e2, "grip": g, "heading": h}})
    if g < min_jaw:
        raise RuntimeError(f"mug grasp missed: jaw closed to {g * 1000:.1f} mm (tcp err {e2 * 1000:.1f} mm)")
    bottom_below_tcp = float(p[2] - table_z)
    # lift so the mug bottom clears the cabinet top
    lift_z = float(drawer["top_z"]) + carry_clear + bottom_below_tcp
    cur, _ = _tcp_now(ctx)
    _move_tcp(ctx, np.array([cur[0], cur[1], lift_z]), rot, tol=0.01, tries=1, settle=0)
    # handle direction expressed in the hand frame (for choosing the placement wrist turn)
    hand = (_q(rot).inv().apply([hd[0], hd[1], 0.0]) if hd else np.zeros(3)).tolist()
    return {"rotation": rot, "bottom_below_tcp": bottom_below_tcp, "handle_in_hand": hand, "grip": g,
            "handle_dir": [float(hd[0]), float(hd[1])] if hd else [0.0, 0.0]}
