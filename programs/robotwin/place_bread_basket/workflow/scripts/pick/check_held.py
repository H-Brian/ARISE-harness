"""Is the bread in the hand? Look for it with the head camera under the lifted gripper.

After the lift the bread hangs between the fingers well above the table. Head
camera and wrist camera (of the holding arm) pixels inside a box around the
TCP, clear of the table and bread-coloured
(golden/brown: red well above blue; the black fingers and the white table are
not) are counted; enough of them means held. Their lowest point is where the
bread's underside hangs now - a bread can slip a couple of centimetres in the
jaws during the lift - so the release height is set from it (``hang_m``: TCP
height above the underside). On a miss the jaws are reopened so the next pass
starts with an open hand. Both cameras, because near the right edge of the
table the head camera's view ends at the hand and the held bread is out of it.
"""

from __future__ import annotations

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

logger = logging.getLogger(__name__)
TABLE_Z = 0.74


class Output(TypedDict):
    route: str
    n_points: int
    held_center: list
    hang_m: float


def _camera(observation: dict[str, Any], name: str) -> dict[str, Any] | None:
    cams = (observation or {}).get("cameras") or []
    if isinstance(cams, dict):
        cams = list(cams.values())
    return next((c for c in cams if c.get("name") == name), None)


def run(ctx: NodeContext, arm_id: int, bread_height_m: float, grasp_height_m: float,
        min_points: int = 40, max_hang_m: float = 0.09) -> Output:
    tcp = ctx.tool("robot.get_tcp_pose", arm_id=int(arm_id))["pose"]["position"]
    t = np.array([tcp["x"], tcp["y"], tcp["z"]])
    obs = ctx.tool("robot.get_observation")
    pws, cols = [], []
    for name in ("head_camera", "left_camera" if int(arm_id) == 0 else "right_camera"):
        cam = _camera(obs, name)
        if cam is None:
            continue
        depth = np.asarray(cam["depth"], dtype=np.float64)
        k = np.asarray(cam["intrinsics"], dtype=np.float64)
        m = np.asarray(cam["pose_mat"], dtype=np.float64)
        hgt, wid = depth.shape
        us, vs = np.meshgrid(np.arange(wid), np.arange(hgt))
        valid = depth > 0
        z = depth[valid]
        pc = np.stack([(us[valid] - k[0, 2]) * z / k[0, 0], (vs[valid] - k[1, 2]) * z / k[1, 1], z], -1)
        pws.append(pc @ m[:3, :3].T + m[:3, 3])
        cols.append(np.asarray(cam["rgb"], dtype=np.float64)[valid])
    pw, col = np.concatenate(pws), np.concatenate(cols)
    bread_col = (col[:, 0] - col[:, 2] > 40) & (col[:, 0] > 120)
    sel = (np.abs(pw[:, 0] - t[0]) < 0.06) & (np.abs(pw[:, 1] - t[1]) < 0.06) & \
          (pw[:, 2] > t[2] - max_hang_m) & (pw[:, 2] < t[2] + 0.05) & (pw[:, 2] > TABLE_Z + 0.03) & bread_col
    n = int(sel.sum())
    held = n >= int(min_points)
    c = pw[sel].mean(axis=0).tolist() if n else [0.0, 0.0, 0.0]
    hang = float(t[2] - np.percentile(pw[sel][:, 2], 2)) if n else float(grasp_height_m)
    hang = max(hang, float(grasp_height_m))
    logger.info("check_held", extra={"data": {"n_points": n, "held": held, "tcp": t.tolist(), "center": c,
                                              "hang_m": hang, "planned_hang_m": grasp_height_m}})
    if not held:
        ctx.tool("robot.open_gripper", arm_id=int(arm_id))
    return {"route": "grasped" if held else "missed", "n_points": n, "held_center": c, "hang_m": hang}
