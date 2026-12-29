"""Carry the held mug over the opened drawer, lower it until its base is just above the drawer
floor, open, and rise straight up. The wrist keeps the rotation it grasped with: with the drawer
open 0.135 m the exposed floor holds the mug and both fingers in any yaw, and not turning the
wrist saves steps and joint travel."""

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
    place: list


FLOOR_BELOW_TOP = 0.085     # drawer floor top lies 85 mm below the cabinet top face (model geometry)
PLATE_EDGE_FROM_BAR = 0.078  # cabinet top plate front edge lies 78 mm behind the closed handle bar
WALL_FROM_BAR = 0.075        # drawer front wall inner face lies 75 mm behind the handle bar
HANDLE_SHIFT = 0.0115        # mug body radius 32 mm, handle reaches 55 mm: centre the footprint, not the body


def run(ctx: NodeContext, drawer: dict, bar_open: list, opened_m: float, bottom_below_tcp: float, handle_dir: list,
        carry_clear: float = 0.05, release_gap: float = 0.004, settle_open: int = 7, rise_m: float = 0.03,
        debug: bool = False) -> Output:
    f = np.array([drawer["front"][0], drawer["front"][1], 0.0])
    bo = np.asarray(bar_open, dtype=float)
    floor_z = float(drawer["top_z"]) - FLOOR_BELOW_TOP
    # middle of the exposed floor: between the cabinet's plate edge and the drawer's front wall
    back = 0.5 * (WALL_FROM_BAR + PLATE_EDGE_FROM_BAR + opened_m)
    hd = np.array([handle_dir[0], handle_dir[1], 0.0])     # the wrist does not turn, so the grasp-time
    target = bo - f * back - HANDLE_SHIFT * hd               # handle direction still holds
    target[2] = floor_z + bottom_below_tcp + release_gap
    cur, rot0 = _tcp_now(ctx)
    flipped = _qd(_q(rot0) * Rotation.from_euler("z", 180, degrees=True))
    rot = _pick_rot(ctx, [rot0, flipped], target, turn_w=0.6)
    if rot is flipped:            # turning the wrist half a turn turns the mug's handle with it
        hd = -hd
        target = bo - f * back - HANDLE_SHIFT * hd
        target[2] = floor_z + bottom_below_tcp + release_gap
    carry_z = float(drawer["top_z"]) + carry_clear + bottom_below_tcp
    _move_tcp(ctx, np.array([target[0], target[1], max(carry_z, cur[2])]), rot, tol=0.008, tries=2)
    err = _move_tcp(ctx, target, rot, tol=0.004, tries=2)
    if debug:
        _debug_snap(ctx, "place_low")
    ctx.tool("robot.open_gripper", settle_steps=int(settle_open))
    up, _ = _tcp_now(ctx)
    # rise just clear of the mug and the drawer walls; staying low keeps the elbow off its stop
    # when the opened drawer sits close to the arm's base
    rise_z = max(float(up[2]) + rise_m, float(drawer["top_z"]) + 0.028)
    _move_tcp(ctx, np.array([up[0], up[1], rise_z]), rot, tol=0.015, tries=1, settle=0)
    log.info("place", extra={"data": {"err": err, "target": target.tolist(), "back_from_bar": back}})
    return {"place": target.tolist()}
