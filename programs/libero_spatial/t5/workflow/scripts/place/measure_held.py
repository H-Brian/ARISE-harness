"""Locate the held bowl in the agentview depth while the hand hovers over the plate, and correct
the hand target so the bowl (not the hand) lands on the plate centre.

Bowl points: back-projected agentview depth, standing > min_h above the table, within radius of
the hand in xy, below the fingertip pads (+ a margin) and not on the fingers' own column.
Their xy centroid plus a fixed bias (centroid -> resting bowl centre after release, calibrated
on development episodes) is where the bowl will land if released from here.
"""
from typing import Any, TypedDict
import logging
import numpy as np
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    place_pose: dict
    above_pose: dict
    bowl_xy: list


def _pose_matrix(pose):
    rot, pos = pose["rotation"], pose["position"]
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]]).as_matrix()
    m[:3, 3] = [pos["x"], pos["y"], pos["z"]]
    return m


def run(ctx, cameras: Any, plate_center: dict, place_pose: dict, table_z: float = -0.011,
        min_h: float = 0.02, radius: float = 0.13, tcp_above_pads: float = 0.107,
        finger_r: float = 0.03, bias_x: float = 0.0119, bias_y: float = 0.0147, max_corr: float = 0.06) -> Output:
    cams = list(cameras.values()) if isinstance(cameras, dict) else cameras
    cam = next(c for c in cams if c.get("name") == "agentview")
    depth = np.asarray(cam["depth"], dtype=np.float64)
    if depth.ndim == 3:
        depth = depth[..., 0]
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    ok = np.isfinite(depth) & (depth > 0)
    z = np.where(ok, depth, 0)
    pc = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], -1)
    m = _pose_matrix(cam["pose"])
    P = (pc @ m[:3, :3].T + m[:3, 3])[ok]
    ee = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    e = np.array([ee["x"], ee["y"], ee["z"]])
    pad_z = e[2] - tcp_above_pads
    dxy = np.linalg.norm(P[:, :2] - e[:2], axis=1)
    sel = (P[:, 2] > table_z + min_h) & (dxy < radius) & (P[:, 2] < pad_z + 0.03)
    sel &= ~((dxy < finger_r) & (P[:, 2] > pad_z - 0.012))
    pts = P[sel]
    if len(pts) < 50:
        log.info("held_not_seen", extra={"data": {"n": int(len(pts))}})
        return {"route": "unmeasured", "place_pose": place_pose, "above_pose": place_pose, "bowl_xy": []}
    c = pts[:, :2].mean(0)
    landing = c + np.array([bias_x, bias_y])
    corr = np.array([plate_center["x"], plate_center["y"]]) - landing
    nc = float(np.linalg.norm(corr))
    if nc > max_corr:
        corr *= max_corr / nc
    pp = {"position": dict(place_pose["position"]), "rotation": place_pose["rotation"]}
    pp["position"]["x"] = float(e[0] + corr[0])
    pp["position"]["y"] = float(e[1] + corr[1])
    ab = {"position": dict(pp["position"]), "rotation": pp["rotation"]}
    ab["position"]["z"] = float(e[2])
    log.info("held_bowl", extra={"data": {"n": int(len(pts)), "centroid": c.tolist(), "ee": e.tolist(),
                                          "corr": corr.tolist(), "zmin": float(pts[:, 2].min()), "zmax": float(pts[:, 2].max())}})
    return {"route": "measured", "place_pose": pp, "above_pose": ab, "bowl_xy": c.tolist()}
