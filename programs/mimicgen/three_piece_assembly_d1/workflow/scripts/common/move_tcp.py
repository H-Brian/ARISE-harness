"""Move the hand so its finger pads sit at (x, y, pad height above the table).

The x, y come from ``point`` (a perceived Vec3) or ``x``/``y``, plus ``dx``/``dy``;
with neither, the hand keeps its current pad x, y (a straight lift).

grasping-direct-ik's leg (robot.go_to_pose with the rotation from robot.grasp_frame,
jaws closing along ``heading_deg``; on this hand heading 180 - the start posture -
closes the jaws along the base frame y axis, measured from a first rollout where
heading 90 closed along x), closed on the hand's own reading in PAD space: the
pad centre is the hand reading plus ``pad_below_hand`` along the hand's actual
approach axis, so a wrist that lags its commanded rotation does not shift where the
part goes. The OSC arm comes to rest a few millimetres short of a commanded pose,
so each further command adds the remaining pad error to the last one (as
aligning-held-tool-to-hole does), until the reading is within tolerance.

``tilt_deg`` leans the approach out along +x (see plan_tilt.py); 0 is straight down.

With ``contact`` the leg is a descent that may legitimately be stopped by what the
held part lands on: it goes down in ``contact_step_m`` legs (a part hanging from
the pads swings on a fast drop and catches a rim) aimed at the target's x, y and
``push_m`` below it, stops as soon as a leg makes no progress (something holds the
part up; an engaged part must not be dragged), and reports ``route = blocked`` when the pads came to rest
more than ``block_m`` above the target (else ``clear``). Without ``contact`` a leg
that ends further than ``fail_m`` from its target raises.

``held_part`` / ``held_hand`` (the part's perceived centre and the pads' reading when
the jaws closed on it) shift the target so the held part, not the pads, lands on
(x, y), along ``held_axes`` only - closing jaws centre the part across their own
closing direction (y), so only the offset along x survives the grasp.
"""
import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    reached_xy: list
    reached: dict
    reached_pad_h: float
    err_xy_mm: float
    err_z_mm: float
    iters: int
    stalls: int
    rot_err_deg: float
    q: list


def _go(ctx: NodeContext, cmd: np.ndarray, rot: dict, max_steps: int) -> int:
    """One servo leg; a stall (the arm held off its goal) is reported, not raised -
    the hand's reading afterwards decides whether the leg landed."""
    try:
        ctx.tool("robot.go_to_pose", pose={"position": {"x": float(cmd[0]), "y": float(cmd[1]), "z": float(cmd[2])},
                                            "rotation": rot}, max_steps=int(max_steps))
        return 0
    except Exception as exc:  # noqa: BLE001
        logger.info("servo stalled", extra={"data": {"error": str(exc)[:300]}})
        return 1


def _quat(q: dict) -> np.ndarray:
    return np.array([q["x"], q["y"], q["z"], q["w"]], dtype=float)


def _pads(ctx: NodeContext, pad_below_hand: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(pad centre, hand position, hand quaternion xyzw) from one hand reading."""
    pose = ctx.tool("robot.get_ee_pose")["pose"]
    p = pose["position"]
    hand = np.array([p["x"], p["y"], p["z"]], dtype=float)
    q = _quat(pose["rotation"])
    approach = Rotation.from_quat(q).apply([0.0, 0.0, 1.0])   # the hand's approach axis (describe_gripper)
    return hand + pad_below_hand * approach, hand, q


def run(
    ctx: NodeContext,
    pad_h: float,
    point: dict | None = None,
    x: float | None = None,
    y: float | None = None,
    dx: float = 0.0,
    dy: float = 0.0,
    table_z: float | None = None,
    heading_deg: float = 180.0,
    tilt_deg: float = 0.0,
    xy_tol: float = 0.0015,
    z_tol: float = 0.003,
    max_iter: int = 4,
    max_steps: int = 120,
    max_corr_m: float = 0.02,
    fail_m: float = 0.008,
    contact: bool = False,
    contact_step_m: float = 0.02,
    contact_max_steps: int = 12,
    push_m: float = 0.004,
    block_m: float = 0.012,
    held_part: dict | None = None,
    held_hand: dict | None = None,
    held_axes: str = "x",
    pad_below_hand: float = 0.107,
) -> Output:
    pad, _, _ = _pads(ctx, pad_below_hand)
    if point is not None:
        x, y = float(point["x"]), float(point["y"])
    x = float(pad[0]) if x is None else float(x)
    y = float(pad[1]) if y is None else float(y)
    if table_z is None:
        table_z = float(ctx.tool("robot.describe_workspace")["surface_z"])
    if held_part is not None and held_hand is not None:
        # the part sits in the jaws where it was gripped: put the PART, not the pads, on (x, y)
        if "x" in held_axes:
            dx -= float(held_part["x"]) - float(held_hand["x"])
        if "y" in held_axes:
            dy -= float(held_part["y"]) - float(held_hand["y"])
    t = np.radians(float(tilt_deg))
    approach = np.array([np.sin(t), 0.0, -np.cos(t)])
    rot = ctx.tool("robot.grasp_frame", approach=approach.tolist(), close_heading_deg=float(heading_deg))["rotation"]
    tgt = np.array([x + dx, y + dy, float(table_z) + float(pad_h)])       # pad target
    cmd = tgt - pad_below_hand * approach                                 # hand command
    stalls, it = 0, 0
    if contact:
        z_end = tgt[2] - push_m
        for it in range(1, int(max_iter) + 1):
            z_next = max(z_end, pad[2] - float(contact_step_m))
            leg = np.array([tgt[0], tgt[1], z_next]) - pad_below_hand * approach
            stalls += _go(ctx, leg, rot, contact_max_steps)
            prev = pad
            pad, hand, q = _pads(ctx, pad_below_hand)
            err = tgt - pad
            if prev[2] - pad[2] < 0.002:
                break          # the leg made no progress: the part rests on something
            if z_next <= z_end + 1e-6 and abs(err[2]) < max(z_tol, push_m + 0.002):
                break          # down at the seat
    else:
        for it in range(1, int(max_iter) + 1):
            stalls += _go(ctx, cmd, rot, max_steps)
            pad, hand, q = _pads(ctx, pad_below_hand)
            err = tgt - pad
            if np.linalg.norm(err[:2]) < xy_tol and abs(err[2]) < z_tol:
                break
            if np.linalg.norm(err) > max_corr_m:
                cmd = tgt - pad_below_hand * approach    # far off (a stall or a limit): re-aim, do not wind up
            else:
                cmd = cmd + err                          # the arm lands short: lead the next command by the residual
    rot_err = float(np.degrees((Rotation.from_quat(q).inv() * Rotation.from_quat(_quat(rot))).magnitude()))
    if not contact and np.linalg.norm(err) > fail_m:
        raise RuntimeError(f"move_tcp: pads rest {np.linalg.norm(err) * 1000:.1f} mm from the target "
                           f"(err xyz mm {np.round(err * 1000, 1).tolist()}, {stalls} stalls, rot err {rot_err:.1f} deg)")
    reached_pad = float(pad[2] - table_z)
    route = "blocked" if (contact and err[2] < -block_m) else "clear"
    out = {"route": route, "reached_xy": [float(pad[0]), float(pad[1])], "reached_pad_h": reached_pad,
           "reached": {"x": float(pad[0]), "y": float(pad[1]), "z": reached_pad},
           "err_xy_mm": float(np.linalg.norm(err[:2]) * 1000), "err_z_mm": float(err[2] * 1000), "iters": it,
           "stalls": stalls, "rot_err_deg": rot_err,
           "q": [round(float(j["position"]), 3) for j in ctx.tool("robot.get_joint_state")["joints"]]}
    logger.info("move_tcp", extra={"data": out})
    return out
