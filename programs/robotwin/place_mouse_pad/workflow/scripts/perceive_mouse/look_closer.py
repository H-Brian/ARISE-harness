"""Second look at the mouse from the wrist camera when the head camera's view is cut.

The head camera sees the whole work area except its near corners: a mouse at
x ~ +-0.25, y ~ -0.2 runs off the image's side or bottom edge, or behind the
arm parked on that side, and its footprint comes out short and misplaced
(a mouse is always clearly elongated, so a cut one also looks too round).
Then the arm on the mouse's side turns its wrist camera straight down over
the coarse position, from look_height_m above it, and the same height-band
perception (perceive_by_height, loaded from this folder) runs on that view.
Otherwise the head-camera result passes through unchanged.
"""

import importlib.util
import logging
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)
_SPEC = importlib.util.spec_from_file_location("_pbh_look", Path(__file__).with_name("perceive_by_height.py"))
_pbh = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_pbh)


class Output(TypedDict):
    obb: dict
    yaw_deg: float
    height_m: float
    length_m: float
    width_m: float
    source: str
    evidence: str


def _mat(pose: dict) -> np.ndarray:
    r, p = pose["rotation"], pose["position"]
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix()
    m[:3, 3] = [p["x"], p["y"], p["z"]]
    return m


def _top_down(psi_deg: float) -> np.ndarray:
    p = np.radians(psi_deg)
    x = np.array([0.0, 0.0, -1.0])
    y = np.array([np.cos(p), np.sin(p), 0.0])
    return np.column_stack([x, y, np.cross(x, y)])


def _cut(mask: Any, aspect: float, min_aspect: float, border_px: int) -> list:
    why = []
    m = np.asarray(mask, dtype=bool) if mask is not None else None
    if m is not None and m.ndim == 2:
        b = border_px
        if m[:b].any() or m[-b:].any() or m[:, :b].any() or m[:, -b:].any():
            why.append("blob touches the image border")
    if aspect < min_aspect:
        why.append(f"footprint too round (L/W {aspect:.2f} < {min_aspect})")
    return why


def run(
    ctx: NodeContext,
    obb: Any = None,
    yaw_deg: float = 0.0,
    height_m: float = 0.0,
    length_m: float = 0.0,
    width_m: float = 0.0,
    mask: Any = None,
    evidence: str = "",
    table_z: float = 0.74,
    min_aspect: float = 1.4,
    border_px: int = 2,
    look_height_m: float = 0.26,
    min_height_m: float = 0.008,
    max_height_m: float = 0.12,
) -> Output:
    L, W = float(length_m), float(width_m)
    why = _cut(mask, L / max(W, 1e-6), min_aspect, border_px)
    passthrough = {"obb": obb, "yaw_deg": float(yaw_deg), "height_m": float(height_m),
                   "length_m": L, "width_m": W, "source": "head_camera"}
    if not why:
        return {**passthrough, "evidence": "head-camera view complete: " + evidence}
    c = obb["center"]
    P = np.array([c["x"], c["y"], table_z])
    arm = 1 if P[0] > 0 else 0
    cam_name = "right_camera" if arm == 1 else "left_camera"
    obs = ctx.tool("robot.get_observation")
    cam = next(f for f in obs["cameras"] if f["name"] == cam_name)
    T_ee = _mat(obs["arms"][arm]["ee_pose"])
    T_cam = _mat(cam["pose"])
    T_ce = np.linalg.inv(T_ee) @ T_cam                # camera in the end-pose frame (fixed mount)
    off, axis = T_ce[:3, 3], T_ce[:3, 2]
    tried = []
    for psi in (90.0, -90.0, 0.0, 180.0):
        R = _top_down(psi)
        a_w = R @ axis
        t = look_height_m / max(-a_w[2], 1e-3)
        E = P - t * a_w - R @ off
        q = Rotation.from_matrix(R).as_quat()
        pose = {"position": {"x": float(E[0]), "y": float(E[1]), "z": float(E[2])},
                "rotation": {"w": float(q[3]), "x": float(q[0]), "y": float(q[1]), "z": float(q[2])}}
        try:
            ok = bool(ctx.tool("robot.plan_to_pose", arm_id=arm, pose=pose).get("reachable"))
        except Exception as e:  # noqa: BLE001
            ok = False
            tried.append({"psi": psi, "error": str(e)[:200]})
        if ok:
            ctx.tool("robot.go_to_pose", arm_id=arm, pose=pose)
            break
        tried.append({"psi": psi, "reachable": False})
    else:
        logger.warning("look_closer: no reachable look pose", extra={"data": {"tried": tried}})
        return {**passthrough, "evidence": f"{'; '.join(why)}; no reachable wrist look pose, head result kept"}
    obs = ctx.tool("robot.get_observation")
    cam = next(f for f in obs["cameras"] if f["name"] == cam_name)
    near = _pbh.run(ctx, frame=cam, plane_point=[0.0, 0.0, table_z], plane_normal=[0.0, 0.0, 1.0],
                    min_height_m=min_height_m, max_height_m=max_height_m, max_footprint_m=0.2, min_points=150,
                    roi_center=[float(P[0]), float(P[1]), table_z], roi_radius_m=0.14)
    logger.info("look_closer", extra={"data": {"why": why, "psi": psi, "near": near["evidence"]}})
    if near["route"] != "found":
        return {**passthrough, "evidence": f"{'; '.join(why)}; wrist look found nothing ({near['evidence']}), head kept"}
    return {"obb": near["obb"], "yaw_deg": float(near["yaw_deg"]), "height_m": float(near["height_m"]),
            "length_m": float(near["length_m"]), "width_m": float(near["width_m"]), "source": cam_name,
            "evidence": f"{'; '.join(why)}; wrist look from {cam_name}: {near['evidence']}"}
