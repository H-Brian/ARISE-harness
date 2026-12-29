"""Fast pose servo on the OSC_POSE delta interface (one sim.apply_policy_action per control step).

The connector's robot.go_to_pose leaves a 1-2 cm steady-state lag and spends its whole tick budget
on a 25 cm move; with a 220-step horizon this primitive instead commands a PD-shaped delta
(gain on the pose error, damping on the measured hand velocity), saturating at the full-scale
5 cm / 0.5 rad per step, and stops as soon as the hand is within tolerance and nearly still.
Optional waypoint: `via_dz` first rises/keeps at least that height before translating.
"""
from typing import TypedDict
import logging, math
import numpy as np
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)
_POS_SCALE, _ROT_SCALE = 0.05, 0.5


class Output(TypedDict):
    reached: bool
    error_m: float
    steps: int
    pose: dict


def _ee(ctx):
    p = ctx.tool("robot.get_ee_pose")["pose"]
    pos = np.array([p["position"][k] for k in "xyz"])
    q = p["rotation"]
    return pos, Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]), p


def servo(ctx, target_pos, target_rot, grip, tol, max_steps, kp=3.0, kd=1.2, rot_kp=2.0, settle_speed=0.004, min_steps=0, max_cmd=1.0, stall_exit=False):
    pos, rot, _ = _ee(ctx)
    prev = pos.copy()
    steps = 0
    err = float(np.linalg.norm(target_pos - pos))
    while steps < max_steps:
        e = target_pos - pos
        v = pos - prev
        err = float(np.linalg.norm(e))
        if steps >= min_steps and err < tol and float(np.linalg.norm(v)) < settle_speed:
            break
        if stall_exit and steps >= 4 and float(np.linalg.norm(v)) < 0.0015:
            break  # stopped by contact (e.g. the held bowl touching the plate)
        cmd = (kp * e - kd * v) / _POS_SCALE
        n = float(np.linalg.norm(cmd))
        if n > max_cmd:
            cmd = cmd * (max_cmd / n)
        rv = (target_rot * rot.inv()).as_rotvec() if target_rot is not None else np.zeros(3)
        rcmd = np.clip(rot_kp * rv / _ROT_SCALE, -1.0, 1.0)
        ctx.tool("sim.apply_policy_action", action=[float(cmd[0]), float(cmd[1]), float(cmd[2]),
                                                    float(rcmd[0]), float(rcmd[1]), float(rcmd[2]), float(grip)])
        steps += 1
        prev = pos
        pos, rot, _ = _ee(ctx)
    err = float(np.linalg.norm(target_pos - pos))
    return err, steps


def run(ctx, pose: dict, tolerance: float = 0.01, max_steps: int = 60, dz: float = 0.0,
        grip: float = -1.0, kp: float = 3.0, kd: float = 1.2, hold_rotation: bool = False,
        max_cmd: float = 1.0, stall_exit: bool = False) -> Output:
    tp = np.array([pose["position"][k] for k in "xyz"], dtype=float)
    tp[2] += dz
    q = pose["rotation"]
    tr = None if hold_rotation else Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]])
    if hold_rotation:
        _, tr, _ = _ee(ctx)
    err, steps = servo(ctx, tp, tr, grip, tolerance, max_steps, kp=kp, kd=kd, max_cmd=max_cmd, stall_exit=stall_exit)
    _, _, ee = _ee(ctx)
    log.info("move", extra={"data": {"target": tp.tolist(), "ee": ee["position"], "err": err, "steps": steps}})
    return {"reached": err < max(2 * tolerance, 0.015), "error_m": err, "steps": steps, "pose": ee}
