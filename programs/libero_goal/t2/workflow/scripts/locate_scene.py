"""Locate the wine bottle and the cabinet's top surface from one RGB-D frame.

Vision only: every number comes from the agentview depth image back-projected
with the camera's intrinsics and pose (adapted from perceiving-objects-by-height:
height above a fitted support plane, connected blobs, footprint gates).

* support plane: the table, fitted from the depth points (lowest strong height
  peak, trimmed SVD) inside a generous work volume.
* bottle: the blob standing 0.12-0.20 m tall with a footprint under 8 cm; its
  axis XY is read from the thin neck (heights 0.09-0.15 m above the table),
  whose centroid is within a few mm of the true axis even from one side.
* cabinet top: the largest flat horizontal patch 0.18-0.26 m above the table
  (the top board), its centre from the patch's 2-98 % extent and its height
  from the patch median.
"""

from __future__ import annotations

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.ndimage import binary_opening, label, uniform_filter1d
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    bottle_xy: list
    bottle_point: dict
    cabinet_point: dict
    bottle_top_z: float
    bottle_base_z: float
    bottle_height: float
    table_z: float
    table_point: list
    cabinet_center: list
    cabinet_top_z: float
    cabinet_extent: list
    ee_start: list
    evidence: str


def _pose_matrix(pose: dict[str, Any]) -> np.ndarray:
    rot, pos = pose["rotation"], pose["position"]
    mat = np.eye(4)
    mat[:3, :3] = Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]]).as_matrix()
    mat[:3, 3] = [pos["x"], pos["y"], pos["z"]]
    return mat


def _cam(obs: dict[str, Any], name: str) -> dict[str, Any]:
    cams = obs.get("cameras") or []
    if isinstance(cams, dict):
        cams = list(cams.values())
    for c in cams:
        if c.get("name") == name:
            return c
    raise RuntimeError(f"no camera {name!r} in observation (have {[c.get('name') for c in cams]})")


def _world_points(cam: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    depth = np.asarray(cam["depth"], dtype=np.float64)
    if depth.ndim == 3:
        depth = depth[..., 0]
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0.05) & (depth < 5.0)
    z = np.where(valid, depth, 0.0)
    pc = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], axis=-1)
    m = _pose_matrix(cam["pose"])
    return pc @ m[:3, :3].T + m[:3, 3], valid


def _table_height(points: np.ndarray) -> float:
    h = points[:, 2]
    lo, hi = np.percentile(h, 1), np.percentile(h, 99)
    counts, edges = np.histogram(h, bins=max(3, int((hi - lo) / 0.002)), range=(lo, hi))
    smooth = uniform_filter1d(counts.astype(float), 3)
    i = int(np.argmax(smooth))
    seed = 0.5 * (edges[i] + edges[i + 1])
    sel = np.abs(h - seed) < 0.006
    return float(np.median(h[sel]))


def run(ctx: NodeContext, camera_name: str = "agentview") -> Output:
    obs = ctx.tool("robot.get_observation")
    cam = _cam(obs, camera_name)
    ee = obs["arms"][0]["ee_pose"]["position"]
    ee_start = [float(ee["x"]), float(ee["y"]), float(ee["z"])]
    world, valid = _world_points(cam)
    pts_valid = world[valid]
    # Table: the dominant horizontal level among points below the end effector.
    near = pts_valid[(pts_valid[:, 2] < ee_start[2] - 0.05) & (pts_valid[:, 2] > ee_start[2] - 0.8)]
    table_z = _table_height(near[::3])
    height = np.where(valid, world[..., 2] - table_z, np.nan)

    # ---- bottle -------------------------------------------------------
    # Only the bottle's neck/shoulder stands 9-20 cm high among the small
    # objects (bowl ~5 cm, cream cheese ~8 cm); the cabinet and rack give big
    # or sliver-shaped blobs there, and the hand starts higher still.
    band = valid & (height > 0.09) & (height < 0.20)
    labels, n = label(band, structure=np.ones((3, 3), dtype=bool))
    cands = []
    for lab in range(1, n + 1):
        m = labels == lab
        if m.sum() < 25:
            continue
        p = world[m]
        hh = height[m]
        top = float(np.percentile(hh, 99))
        ext = np.percentile(p[:, :2], 98, axis=0) - np.percentile(p[:, :2], 2, axis=0)
        cands.append({"m": m, "top": top, "ext": ext, "n": int(m.sum()),
                      "c": np.median(p[:, :2], axis=0), "lo": float(np.percentile(hh, 2))})
    summary = [(round(c["top"], 3), round(c["lo"], 3), [round(float(v), 3) for v in c["ext"]],
                [round(float(v), 3) for v in c["c"]], c["n"]) for c in cands]
    bottles = [c for c in cands if 0.13 <= c["top"] <= 0.19 and max(c["ext"]) <= 0.06 and c["lo"] < 0.11]
    if not bottles:
        raise RuntimeError(f"bottle not found: no 9-20 cm blob topping 13-19 cm with <6 cm footprint; blobs={summary}")
    b = max(bottles, key=lambda c: c["n"])
    p = world[b["m"]]
    hh = height[b["m"]]
    neck = p[(hh > 0.10) & (hh < b["top"] - 0.005)]
    if len(neck) < 10:
        neck = p
    bxy = np.median(neck[:, :2], axis=0)
    # One view sees only the near half of the round neck, so its points sit
    # about 0.75 x radius toward the camera; push the estimate back along the
    # horizontal viewing ray by that much (radius from the neck's own width).
    cpos = cam["pose"]["position"]
    ray = bxy - np.array([cpos["x"], cpos["y"]])
    ray /= max(np.linalg.norm(ray), 1e-6)
    across = np.array([-ray[1], ray[0]])
    w = neck[:, :2] @ across
    radius = 0.5 * float(np.percentile(w, 95) - np.percentile(w, 5))
    radius = float(np.clip(radius, 0.004, 0.012))
    bxy = bxy + 0.75 * radius * ray
    bottle_top = table_z + b["top"]

    # ---- cabinet top board -------------------------------------------------
    cab = valid & (height > 0.17) & (height < 0.27)
    labels, n = label(cab, structure=np.ones((3, 3), dtype=bool))
    best = None
    for lab in range(1, n + 1):
        m = labels == lab
        if m.sum() < 200:
            continue
        hh = height[m]
        med = float(np.median(hh))
        flat = m & (np.abs(height - med) < 0.006)
        if best is None or flat.sum() > best[1].sum():
            best = (med, flat)
    if best is None:
        raise RuntimeError("cabinet top not found: no flat patch 0.17-0.27 m above the table")
    med, flat = best
    cp = world[flat]
    lo = np.percentile(cp[:, :2], 2, axis=0)
    hi = np.percentile(cp[:, :2], 98, axis=0)
    cc = 0.5 * (lo + hi)
    cab_top_z = float(np.median(cp[:, 2]))
    ev = (f"table z={table_z:.3f}; bottle at ({bxy[0]:.3f},{bxy[1]:.3f}) top {bottle_top:.3f} "
          f"({b['top'] * 1000:.0f} mm tall, {len(neck)} neck px); cabinet top centre ({cc[0]:.3f},{cc[1]:.3f}) "
          f"z={cab_top_z:.3f} size {hi[0] - lo[0]:.3f}x{hi[1] - lo[1]:.3f}; ee {np.round(ee_start, 3).tolist()}")
    try:
        logger.info("hand", extra={"data": {"gripper": ctx.tool("robot.describe_gripper"),
                                            "arm": ctx.tool("robot.describe_arm"),
                                            "ws": ctx.tool("robot.describe_workspace"),
                                            "ee": ctx.tool("robot.get_ee_pose"),
                                            "gp": ctx.tool("robot.get_gripper_pose")}})
    except Exception as exc:  # noqa: BLE001
        logger.info("hand", extra={"data": {"err": str(exc)[:500]}})
    logger.info("scene", extra={"data": {"evidence": ev, "blobs": summary,
                                         "cam_pose": cam["pose"], "arm_keys": list(obs["arms"][0].keys())}})
    return {
        "route": "found",
        "bottle_xy": [float(bxy[0]), float(bxy[1])],
        "bottle_point": {"x": float(bxy[0]), "y": float(bxy[1]), "z": float(bottle_top)},
        "cabinet_point": {"x": float(cc[0]), "y": float(cc[1]), "z": cab_top_z},
        "bottle_top_z": float(bottle_top),
        "bottle_base_z": float(table_z),
        "bottle_height": float(b["top"]),
        "table_z": float(table_z),
        "table_point": [float(ee_start[0]), float(ee_start[1]), float(table_z)],
        "cabinet_center": [float(cc[0]), float(cc[1])],
        "cabinet_top_z": cab_top_z,
        "cabinet_extent": [float(hi[0] - lo[0]), float(hi[1] - lo[1])],
        "ee_start": ee_start,
        "evidence": ev,
    }
