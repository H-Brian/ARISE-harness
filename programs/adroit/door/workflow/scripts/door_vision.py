"""Shared helpers of the door program: poses, the door measured from RGB-D, and the hand's one-step motion.

World frame in metres: x to the right along the closed door, y away from the robot, z up from the table top.
The door's sizes below are the known dimensions of the door (like a CAD model); where it stands and how far it is
open are always measured from the cameras."""
import numpy as np

POST_R = 0.05          # radius of the two red door posts; the right post is the hinge line
LEAF_HALF = 0.05       # half thickness of the door leaf
LEAF_IN, LEAF_OUT = 0.11, 0.51   # the leaf's rounded edges are centred at these distances from the hinge
LEAF_HALF_H = 0.25     # half height of the leaf
HUB_R = 0.05           # radius of the round handle hub
HUB_BELOW_MID = 0.025  # the hub's axis is this far below the middle of the leaf
LEVER_R = 0.02         # radius of the handle's lever
LEVER_MID = 0.10       # the lever's middle is this far to the side of the hub's axis
CAMERA = "vil_camera"  # the scene camera above and behind the hand


# ---- poses
def to_mat(p):
    q = p["rotation"]; w, x, y, z = q["w"], q["x"], q["y"], q["z"]
    M = np.eye(4)
    M[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    M[:3, 3] = [p["position"][k] for k in "xyz"]
    return M


def to_pose(M):
    R = np.asarray(M, float)[:3, :3]
    K = np.array([[R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0],
                  [R[0, 1] + R[1, 0], R[1, 1] - R[0, 0] - R[2, 2], 0, 0],
                  [R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], R[2, 2] - R[0, 0] - R[1, 1], 0],
                  [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], np.trace(R)]]) / 3.0
    v = np.linalg.eigh(K)[1][:, -1]          # x, y, z, w
    v = v if v[3] >= 0 else -v
    return {"position": {k: float(M[i][3]) for i, k in enumerate("xyz")},
            "rotation": {"w": float(v[3]), "x": float(v[0]), "y": float(v[1]), "z": float(v[2])}}


def at(x, y, z):
    return {"position": {"x": float(x), "y": float(y), "z": float(z)}, "rotation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0}}


def point(p):
    return np.array([p["position"][k] for k in "xyz"], float)


def rot(axis, angle):
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def turn_about(M, axis, angle, point):
    """Pose M turned by `angle` about the line through `point` along `axis`."""
    R, p, out = rot(axis, angle), np.asarray(point, float), np.array(M, float)
    out[:3, :3] = R @ out[:3, :3]
    out[:3, 3] = R @ (out[:3, 3] - p) + p
    return out


def leaf_dirs(angle):
    """Unit vectors of the leaf opened by `angle`: from the hinge to its free edge, and out of its back side."""
    return np.array([-np.cos(angle), -np.sin(angle), 0.0]), np.array([-np.sin(angle), np.cos(angle), 0.0])


# ---- camera
def look(ctx, size=240, camera=CAMERA):
    """World points (N x 3) and their colours (N x 3, 0..1) of one RGB-D frame."""
    f = ctx.tool("robot.get_camera_frame", camera_name=camera, width=size, height=size)
    depth, K, M = np.asarray(f["depth"], float), np.asarray(f["intrinsics"], float), to_mat(f["pose"])
    v, u = np.indices(depth.shape)
    ok = np.isfinite(depth) & (depth > 0.05) & (depth < 3.0)
    z = depth[ok]
    cam = np.stack([(u[ok] - K[0, 2]) * z / K[0, 0], (v[ok] - K[1, 2]) * z / K[1, 1], z], axis=1)
    return cam @ M[:3, :3].T + M[:3, 3], np.asarray(f["rgb"], float)[ok] / 255.0


def is_red(c):
    return (c[:, 0] > 0.12) & (c[:, 1] < 0.12 * c[:, 0]) & (c[:, 2] < 0.12 * c[:, 0])


def is_wood(c):
    """The leaf's brown wood: green a third to a half of red, almost no blue."""
    r = np.maximum(c[:, 0], 1e-6)
    return (c[:, 0] > 0.08) & (c[:, 1] / r > 0.18) & (c[:, 1] / r < 0.62) & (c[:, 2] / r < 0.3)


def is_metal(c):
    """The handle's grey foil: the three channels nearly equal."""
    return (c.max(1) - c.min(1) < 0.06) & (c.max(1) > 0.1)


def fit_circle(p, radius):
    """Centre of a circle of known radius through 2-D points seen from outside (robust Gauss-Newton)."""
    A = np.column_stack([2 * p, np.ones(len(p))])
    c = np.linalg.lstsq(A, (p ** 2).sum(1), rcond=None)[0][:2]
    if np.linalg.norm(c - p.mean(0)) > 2 * radius:
        c = p.mean(0)
    for _ in range(30):
        d = p - c
        n = np.linalg.norm(d, axis=1) + 1e-9
        e = n - radius
        w = 1.0 / (1.0 + (e / 0.002) ** 2)
        J = -d / n[:, None]
        step = np.linalg.solve((J * w[:, None]).T @ J + 1e-9 * np.eye(2), -(J * w[:, None]).T @ e)
        c = c + np.clip(step, -0.02, 0.02)
    return c


def leaf_angle(pts, col, hinge, guess, back=0.12, ahead=0.35):
    """The door's opening angle: the angle at which the known leaf shape best explains the brown points around the hinge
    (the point on the hinge line at the leaf's mid height). It is searched near the last angle, coarse to fine.
    Returns (angle, mean distance in m, points used)."""
    q = pts - hinge
    r = np.hypot(q[:, 0], q[:, 1])
    keep = is_wood(col) & (r > 0.10) & (r < 0.60) & (np.abs(q[:, 2]) < LEAF_HALF_H + 0.02) & (pts[:, 2] > 0.02)
    q = q[keep]
    if len(q) < 60:
        return guess, 1.0, len(q)
    q = q[::max(1, len(q) // 700)]

    def cost(a):
        u, n = leaf_dirs(a)
        along, off = q[:, :2] @ u[:2], q[:, :2] @ n[:2]
        side = np.hypot(along - np.clip(along, LEAF_IN, LEAF_OUT), off) - LEAF_HALF
        d = np.abs(np.maximum(side, np.abs(q[:, 2]) - LEAF_HALF_H))
        return np.minimum(d, 0.03).mean()
    lo, hi, n = guess - back, guess + ahead, 25
    for _ in range(4):
        grid = np.linspace(lo, hi, n)
        c = [cost(a) for a in grid]
        best, w = grid[int(np.argmin(c))], (hi - lo) / (n - 1)
        lo, hi, n = best - w, best + w, 9
    return float(np.clip(best, -0.02, 1.6)), float(min(c)), int(keep.sum())


def door_angle(ctx, hinge, guess):
    pts, col = look(ctx)
    return leaf_angle(pts, col, hinge, guess)[0]


# ---- hand
def palm(ctx):
    return to_mat(ctx.tool("robot.get_ee_pose")["pose"])


def palm_target(ctx):
    return to_mat(ctx.tool("robot.get_observation")["palm_target"])


def step_to(ctx, goal, speed, position_only=True):
    """One control step of the palm toward a pose, or toward a position when the orientation is free."""
    if np.ndim(goal) == 1:
        M = palm_target(ctx); M[:3, 3] = goal
        goal = M
    ctx.tool("robot.go_to_pose", pose=to_pose(goal), max_steps=1, speed=speed, pos_tol=0.0, rot_tol=0.0,
             position_only=bool(position_only))
