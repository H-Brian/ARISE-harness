"""Plan the right arm's carry of the held block to just above the pad.

The block's pose in the right gripper is fixed by the grasp: block pose measured by the cameras at
the handover, gripper centre read back after the jaws closed. The block may arrive at any heading
(the pad is a square and the check is on position only). Headings are tried smallest turn first,
but those that put the wrist more than ``max_outward`` outboard of the right shoulder go last: with
the handover heading (jaw pointing -x) a pad far to the right puts the wrist out at the arm's limit,
where the planner still finds a path but the drives fall centimetres short and the block swings.
The first heading whose hover pose (block bottom ``hover`` above the pad top) and set-down pose
(bottom ``clearance`` above it) both plan is used.
"""
from __future__ import annotations

import logging
import os
import sys
from typing import TypedDict

import numpy as np
from gap import NodeContext
from gap_core.types import OrientedBoundingBox, Se3Pose

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
import hb_lib as hb  # noqa: E402

log = logging.getLogger(__name__)

YAW_STEPS_DEG = [0.0, 15.0, -15.0, 30.0, -30.0, 45.0, -45.0, 60.0, -60.0, 75.0, -75.0, 90.0, -90.0]


class Output(TypedDict):
    hover: Se3Pose
    down: Se3Pose
    tcp_in_block: Se3Pose
    hover_bottom_z: float
    hover_block_yaw: float


def run(ctx: NodeContext, pad_obb: OrientedBoundingBox, block_obb: OrientedBoundingBox, block_pose: Se3Pose,
        right_tcp: Se3Pose, hover: float = 0.06, clearance: float = 0.008,
        max_tries: int = 8, max_outward: float = 0.15) -> Output:
    half_h = float(block_obb["extent"]["z"])
    T_blk = hb.mat_of(block_pose)
    T_bt = np.linalg.inv(T_blk) @ hb.mat_of(right_tcp)
    yaw0 = float(np.arctan2(T_blk[1, 0], T_blk[0, 0]))
    pad = hb.vec(pad_obb["center"])
    def down_pose(d):
        yaw = yaw0 + np.deg2rad(d)
        return yaw, hb.ee_from_tcp(hb.block_mat([pad[0], pad[1], pad[2] + clearance + half_h], yaw) @ T_bt)

    def reach(d):
        return hb.wrist_outward(hb.tcp_from_ee(down_pose(d)[1]), 1)

    steps = [d for d in YAW_STEPS_DEG if reach(d) <= max_outward]
    steps += sorted([d for d in YAW_STEPS_DEG if d not in steps], key=reach)
    tried = []
    for d in steps[:max_tries]:
        yaw, T_down = down_pose(d)
        T_hover = T_down.copy()
        T_hover[2, 3] += hover
        ok = hb.reachable(ctx, 1, T_hover) and hb.reachable(ctx, 1, T_down)
        tried.append([d, round(reach(d), 3), ok])
        if ok:
            log.info("place plan", extra={"data": {"yaw_step_deg": d, "tried": tried,
                                                   "tcp_in_block": np.round(T_bt[:3, 3], 4).tolist()}})
            return {"hover": hb.pose_of_mat(T_hover), "down": hb.pose_of_mat(T_down),
                    "tcp_in_block": hb.pose_of_mat(T_bt), "hover_bottom_z": float(pad[2] + clearance + hover),
                    "hover_block_yaw": float(yaw)}
    raise RuntimeError(f"no reachable place over pad {np.round(pad, 3).tolist()}: {tried}")
