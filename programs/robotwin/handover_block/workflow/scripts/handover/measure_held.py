"""Re-measure the block once it hangs in the right gripper alone (left released and gone home).

The right jaws centre the block across their closing axis and the left release can nudge it, so
the block is located again from the cameras (centre, heading and bottom of the part below the right
fingers); placement uses this pose with the right gripper centre read now. Fails when no block hangs
where the right hand is (it stayed in the left gripper or dropped).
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


class Output(TypedDict):
    block_pose: Se3Pose
    right_tcp: Se3Pose


def run(ctx: NodeContext, observation: dict, block_obb: OrientedBoundingBox, block_pose_before: Se3Pose,
        grip_above_bottom: float = 0.12, max_offset: float = 0.04) -> Output:
    half_h = float(block_obb["extent"]["z"])
    tcp = ctx.tool("robot.get_tcp_pose", arm_id=1)["pose"]
    T_tcp = hb.mat_of(tcp)
    R0 = hb.mat_of(block_pose_before)[:3, :3]
    yaw0 = float(np.arctan2(R0[1, 0], R0[0, 0]))
    bottom_exp = T_tcp[2, 3] - grip_above_bottom
    m = hb.measure_block(observation, bottom_exp - 0.03, bottom_exp + 0.08, yaw_hint=yaw0 % (np.pi / 2))
    off = np.asarray(m["xy"]) - T_tcp[:2, 3]
    log.info("held by right", extra={"data": {"xy": np.round(m["xy"], 4).tolist(), "tcp_xy": np.round(T_tcp[:2, 3], 4).tolist(),
                                             "offset": np.round(off, 4).tolist(), "bottom": m["bottom"],
                                             "bottom_expected": bottom_exp, "fit_cost": m["cost"], "n": m["n"]}})
    if np.linalg.norm(off) > max_offset or abs(m["bottom"] - bottom_exp) > 0.04:
        raise RuntimeError(f"block not in the right gripper: block xy {np.round(m['xy'], 3).tolist()} bottom "
                           f"{m['bottom']:.3f}, right tcp {np.round(T_tcp[:3, 3], 3).tolist()}")
    # heading: the measured one (mod 90) nearest the pre-grasp heading
    k = np.round((yaw0 - m["yaw"]) / (np.pi / 2))
    yaw = m["yaw"] + k * np.pi / 2
    bottom = m["bottom"] if m["cost"] < 0.0025 else bottom_exp
    xy = m["xy"] if m["cost"] < 0.0025 else hb.mat_of(block_pose_before)[:2, 3]
    T_block = hb.block_mat([xy[0], xy[1], bottom + half_h], yaw)
    return {"block_pose": hb.pose_of_mat(T_block), "right_tcp": tcp}
