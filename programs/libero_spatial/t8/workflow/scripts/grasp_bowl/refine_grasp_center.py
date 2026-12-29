"""Re-centre the rim grasp from the wrist camera at the hover pose.

At the hover the downward wrist camera looks straight at the bowl from
~15 cm: back-project its depth, keep points near the planned bowl centre
between the table and the fingertips (the gripper's own rows at the bottom of
the image are dropped), take the top ring and fit a circle. Its centre moves
the grasp (and the carry offset stays the planned one, since the hand moves
with it). A fit failing its gates leaves the plan unchanged.
"""
import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    grasp_pose: dict
    shift_m: float
    refined: bool


def _world(frame):
    d = np.asarray(frame["depth"], dtype=np.float64)
    if d.ndim == 3:
        d = d[..., 0]
    k = np.asarray(frame["intrinsics"], dtype=np.float64)
    h, w = d.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(d) & (d > 0.03) & (d < 1.0)
    z = np.where(valid, d, 0.0)
    cam = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], axis=-1)
    r, p = frame["pose"]["rotation"], frame["pose"]["position"]
    R = Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix()
    return cam @ R.T + np.array([p["x"], p["y"], p["z"]]), valid, vs


def _circle(xy):
    a = np.column_stack([2 * xy[:, 0], 2 * xy[:, 1], np.ones(len(xy))])
    s, *_ = np.linalg.lstsq(a, (xy ** 2).sum(1), rcond=None)
    c = s[:2]
    return c, float(np.sqrt(max(s[2] + c @ c, 0.0)))


def run(ctx: NodeContext, grasp_pose: dict, bowl_obb: dict, table_z: float,
        camera_name: str = "robot0_eye_in_hand", max_shift: float = 0.008, tilted_top: float = 0.058, gripper_rows_from: int = 400) -> Output:
    obs = ctx.tool("robot.get_observation")
    cams = obs["cameras"] if isinstance(obs["cameras"], list) else list(obs["cameras"].values())
    frame = next(c for c in cams if c.get("name") == camera_name)
    W, valid, vs = _world(frame)
    c0 = np.array([bowl_obb["center"]["x"], bowl_obb["center"]["y"]])
    h = W[..., 2] - table_z
    near = valid & (vs < gripper_rows_from) & (np.linalg.norm(W[..., :2] - c0, axis=-1) < 0.075) & (h > 0.02) & (h < 0.09)
    out = {"grasp_pose": grasp_pose, "shift_m": 0.0, "refined": False}
    info = {"n": int(near.sum())}
    top_seen = float(bowl_obb["center"]["z"]) + float(bowl_obb["extent"]["z"]) - float(table_z)
    if top_seen > tilted_top:
        # a tilted bowl's top ring is only its high side: its circle is not the
        # bowl's centre (measured 10-14 mm off), keep the plan
        info["skipped"] = f"tilted bowl (rim {top_seen * 1000:.0f} mm)"
    elif near.sum() > 300:
        P = W[near]
        top = float(np.percentile(P[:, 2], 99))
        ring = P[P[:, 2] > top - 0.006][:, :2]
        info["n_ring"] = int(len(ring))
        if len(ring) > 60:
            c, r = _circle(ring)
            for _ in range(3):
                res = np.abs(np.linalg.norm(ring - c, axis=1) - r)
                keep = res < max(0.003, 2.5 * np.median(res))
                if keep.sum() < 40:
                    break
                c, r = _circle(ring[keep])
            sh = c - c0
            info.update(center=c.round(4).tolist(), r=round(r, 4), shift=sh.round(4).tolist())
            if 0.044 <= r <= 0.058 and np.linalg.norm(sh) < max_shift:
                g = {"position": dict(grasp_pose["position"]), "rotation": grasp_pose["rotation"]}
                g["position"]["x"] = float(g["position"]["x"] + sh[0])
                g["position"]["y"] = float(g["position"]["y"] + sh[1])
                out = {"grasp_pose": g, "shift_m": float(np.linalg.norm(sh)), "refined": True}
    log.info("recentre", extra={"data": info})
    return out
