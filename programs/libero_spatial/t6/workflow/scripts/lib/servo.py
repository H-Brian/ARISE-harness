"""Closed-loop Cartesian servo on the OSC_POSE action space (one control step per call).

Each step reads the TCP pose (robot.get_ee_pose, robot-base frame), commands a delta
action toward the target (full scale = 5 cm / 0.5 rad per step) and holds the wrist at
`rot` (a quaternion). Returns the number of steps used and the final error."""
import numpy as np
from scipy.spatial.transform import Rotation

POS_SCALE = 0.05
ROT_SCALE = 0.5


def _R(q):
    return Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]])


def tcp(ctx):
    p = ctx.tool("robot.get_ee_pose")["pose"]
    return np.array([p["position"][k] for k in "xyz"]), p["rotation"]


def step(ctx, dpos, drot, grip):
    a = list(np.clip(dpos, -1, 1)) + list(np.clip(drot, -1, 1)) + [float(grip)]
    ctx.tool("sim.apply_policy_action", action=[float(v) for v in a])


def move(ctx, target, rot, grip, max_steps=40, tol=0.008, gain=1.5, vmax=1.0, settle=0, rtol=10.0, ki=0.3):
    """Servo the TCP to `target` (3-vector) and the wrist to `rot` (stops when the
    position error < tol and rotation error < rtol rad). grip: -1 open, +1 close."""
    target = np.asarray(target, dtype=float)
    Rt = _R(rot)
    n = 0
    err = np.inf
    integ = np.zeros(3)
    for n in range(1, max_steps + 1):
        p, q = tcp(ctx)
        e = target - p
        err = float(np.linalg.norm(e))
        rv = (Rt * _R(q).inv()).as_rotvec()
        if err < tol and np.linalg.norm(rv) < rtol:
            n -= 1
            break
        # PI: the integral removes the steady error the controller's null-space pull
        # leaves near full extension; it only accumulates once close to the target.
        if err < 0.03:
            integ = np.clip(integ + e, -0.05, 0.05)
        d = (gain * e + ki * integ) / POS_SCALE
        m = np.max(np.abs(d))
        if m > vmax:
            d = d * (vmax / m)
        step(ctx, d, rv / ROT_SCALE, grip)
    for _ in range(settle):
        step(ctx, np.zeros(3), np.zeros(3), grip)
    p, q = tcp(ctx)
    return {"steps": n + settle, "err": float(np.linalg.norm(target - p)), "pos": p.tolist(),
            "rot_err": float(np.linalg.norm((Rt * _R(q).inv()).as_rotvec()))}


def hold(ctx, rot, grip, steps):
    p, _ = tcp(ctx)
    Rt = _R(rot)
    for _ in range(steps):
        cur, q = tcp(ctx)
        rv = (Rt * _R(q).inv()).as_rotvec()
        step(ctx, (p - cur) / POS_SCALE, rv / ROT_SCALE, grip)
    return steps
