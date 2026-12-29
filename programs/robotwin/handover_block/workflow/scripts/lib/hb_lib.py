"""Shared geometry and RGB-D helpers for the handover_block graph (no tool calls that move anything)."""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial.transform import Rotation

log = logging.getLogger("hb_lib")

TABLE_Z = 0.74
BLOCK_HALF = 0.03          # half side of the block's square cross-section
TCP_OFFSET = 0.12          # gripper centre along the end pose's +x
SCENE_CAMERAS = ("head_camera", "front_camera")


# ---------------------------------------------------------------- poses
def quat_wxyz(R: np.ndarray) -> dict[str, float]:
    q = Rotation.from_matrix(R).as_quat()  # xyzw
    return {"w": float(q[3]), "x": float(q[0]), "y": float(q[1]), "z": float(q[2])}


def rot_of(q: dict) -> np.ndarray:
    return Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()


def vec(p: Any) -> np.ndarray:
    if isinstance(p, dict):
        return np.array([p["x"], p["y"], p["z"]], float)
    return np.asarray(p, float)


def v3(a) -> dict[str, float]:
    return {"x": float(a[0]), "y": float(a[1]), "z": float(a[2])}


def pose(pos, R) -> dict:
    return {"position": v3(pos), "rotation": quat_wxyz(R)}


def mat_of(p: dict) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = rot_of(p["rotation"])
    T[:3, 3] = vec(p["position"])
    return T


def pose_of_mat(T: np.ndarray) -> dict:
    return pose(T[:3, 3], T[:3, :3])


def rz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def grasp_frame(approach, finger) -> np.ndarray:
    """End-pose rotation whose +x is ``approach`` and +y (the jaw closing axis) is ``finger``."""
    a = np.asarray(approach, float)
    a = a / np.linalg.norm(a)
    f = np.asarray(finger, float)
    f = f - a * (f @ a)
    f = f / np.linalg.norm(f)
    return np.stack([a, f, np.cross(a, f)], 1)


def approach_frame(yaw: float, pitch_deg: float) -> np.ndarray:
    """Horizontal heading ``yaw`` tilted down by ``pitch_deg`` about the (horizontal) jaw axis."""
    t = np.deg2rad(pitch_deg)
    a = [np.cos(yaw) * np.cos(t), np.sin(yaw) * np.cos(t), -np.sin(t)]
    f = [-np.sin(yaw), np.cos(yaw), 0.0]
    return grasp_frame(a, f)


def ee_from_tcp(T_tcp: np.ndarray, back: float = 0.0) -> np.ndarray:
    """End pose for a gripper-centre pose, optionally backed off along the approach axis."""
    T = T_tcp.copy()
    T[:3, 3] = T_tcp[:3, 3] - (TCP_OFFSET + back) * T_tcp[:3, 0]
    return T


def tcp_from_ee(T_ee: np.ndarray) -> np.ndarray:
    T = T_ee.copy()
    T[:3, 3] = T_ee[:3, 3] + TCP_OFFSET * T_ee[:3, 0]
    return T


def block_mat(center, yaw: float) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = rz(yaw)
    T[:3, 3] = vec(center)
    return T


SHOULDER_X = {0: -0.30, 1: 0.30}   # the arms' home end poses sit near x = -/+0.30
WRIST_BACK = 0.24                  # wrist roughly this far behind the gripper centre along the approach


def wrist_outward(T_tcp: np.ndarray, arm_id: int) -> float:
    """How far (m) the wrist sits outboard of its shoulder, sideways (left: -x, right: +x).

    The planner accepts poses with the wrist far outboard, but there the drives fall short of the
    planned pose by centimetres and the hand sweeps into the block or sets it swinging.
    """
    wx = T_tcp[0, 3] - WRIST_BACK * T_tcp[0, 0]
    return float(SHOULDER_X[arm_id] - wx) if arm_id == 0 else float(wx - SHOULDER_X[arm_id])


def reachable(ctx, arm_id: int, T_ee: np.ndarray) -> bool:
    r = ctx.tool("robot.plan_to_pose", arm_id=arm_id, pose=pose_of_mat(T_ee))
    return bool(isinstance(r, dict) and r.get("reachable"))


# ---------------------------------------------------------------- RGB-D
def world_points(cam: dict) -> tuple[np.ndarray, np.ndarray]:
    depth = np.asarray(cam["depth"], dtype=float)
    K = np.asarray(cam["intrinsics"], dtype=float)
    T = np.asarray(cam["pose_mat"], dtype=float)
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    x = (u - K[0, 2]) * depth / K[0, 0]
    y = (v - K[1, 2]) * depth / K[1, 1]
    P = np.stack([x, y, depth, np.ones_like(depth)], -1).reshape(-1, 4) @ T.T
    return P[:, :3].reshape(H, W, 3), depth > 0


def colour_points(obs: dict, colour: str, cameras=SCENE_CAMERAS, erode: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """World points of the eroded red / blue pixels of the given cameras, plus the mean camera xy."""
    cams = {c["name"]: c for c in obs["cameras"]}
    pts, cxy = [], []
    for nm in cameras:
        c = cams[nm]
        P, valid = world_points(c)
        rgb = np.asarray(c["rgb"]).astype(int)
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        if colour == "red":
            m = (r > 120) & (g < 80) & (b < 80)
        else:
            m = (b > 120) & (r < 80) & (g < 80)
        m = valid & m
        if erode:
            m = binary_erosion(m, iterations=erode)
        pts.append(P[m])
        cxy.append(np.asarray(c["pose_mat"], float)[:2, 3])
    return np.concatenate(pts), np.mean(cxy, 0)


def measure_block(obs: dict, z_lo: float, z_hi: float, yaw_hint: float | None = None,
                  min_points: int = 80) -> dict:
    """Centre xy, heading (mod 90 deg) and bottom height of the block from red points in a height band.

    Used on the block while it hangs in a gripper: the band keeps the part below the fingers.
    """
    red, cam_xy = colour_points(obs, "red")
    bottom = float(np.percentile(red[:, 2], 1)) if len(red) else float("nan")
    band = red[(red[:, 2] > z_lo) & (red[:, 2] < z_hi)]
    if len(band) < min_points:
        raise RuntimeError(f"held block not visible: {len(band)} red points in z [{z_lo:.3f}, {z_hi:.3f}]")
    grid = None
    if yaw_hint is not None:
        grid = yaw_hint + np.deg2rad(np.arange(-20.0, 20.5, 0.5))
    cost, yaw, cxy = fit_square(band[:, :2], cam_xy, yaw_grid=grid)
    return {"xy": cxy, "yaw": yaw, "bottom": bottom, "cost": cost, "n": int(len(band))}


def fit_square(xy: np.ndarray, cam_xy: np.ndarray, half: float = BLOCK_HALF,
               yaw_grid=None) -> tuple[float, float, np.ndarray]:
    """Fit a square cross-section (side 2*half) to points on its camera-facing faces.

    For each candidate yaw the two camera-facing faces are the 2nd/98th percentiles of the points in
    the box frame; the cost is the mean distance of points to the nearer of those two faces. Returns
    (cost, yaw in [0, pi/2), centre xy).
    """
    if yaw_grid is None:
        yaw_grid = np.deg2rad(np.arange(0.0, 90.0, 0.5))
    best = None
    for yaw in yaw_grid:
        c, s = np.cos(yaw), np.sin(yaw)
        R = np.array([[c, s], [-s, c]])  # world -> box
        uv = xy @ R.T
        side = np.sign(cam_xy @ R.T - uv.mean(0))
        face = np.where(side > 0, np.percentile(uv, 98, 0), np.percentile(uv, 2, 0))
        res = np.minimum(np.abs(uv[:, 0] - face[0]), np.abs(uv[:, 1] - face[1]))
        cost = float(np.mean(np.minimum(res, 0.01)))
        if best is None or cost < best[0]:
            best = (cost, float(yaw % (np.pi / 2)), (face - side * half) @ R)
    return best
