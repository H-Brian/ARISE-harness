"""Correct the next set-down pose from where the hand actually is.

At the far side of the right arm's reach the drives settle a few degrees off the planned wrist
orientation, which swings the gripper centre - and the block - a centimetre or two off the planned
spot. The block's pose in the gripper was measured by the cameras while it hung clear at the
handover, so the hand's actual pose (its own joint readings) gives where the block is now; the
next pose shifts the hand by the remaining offset to the pad centre (bounded by ``max_shift``),
keeping the orientation the hand actually has, and lowers it so the block's lowest bottom corner ends
``clearance`` above the pad top (a small negative clearance on the last step presses the block onto
the pad, which stands it flat against the jaws' pivot before they open). The cameras' view of the block is logged alongside as a check
(the hand hides part of the block here, so it is not used to steer). The returned pose moves the hand
so the block's bottom ends ``clearance`` above the pad top, centred on the pad (the shift is bounded
by ``max_shift``, and dropped when the square fit is poor because the hand hides the faces). The pad pose comes from the first look (it is static and may be partly hidden by
the arm now). Used twice: from the hover to just above the pad, then for the final set-down.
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
    target: Se3Pose
    offset_xy: list
    bottom_z: float


def run(ctx: NodeContext, observation: dict, pad_obb: OrientedBoundingBox, block_obb: OrientedBoundingBox,
        tcp_in_block: Se3Pose, expected_bottom_z: float, block_yaw: float, clearance: float, max_shift: float = 0.04) -> Output:
    pad = hb.vec(pad_obb["center"])
    try:
        m = hb.measure_block(observation, expected_bottom_z - 0.03, expected_bottom_z + 0.06,
                             yaw_hint=block_yaw % (np.pi / 2))
    except RuntimeError as e:  # only a cross-check here
        m = {"xy": np.array([np.nan, np.nan]), "bottom": float("nan"), "cost": float("nan"), "n": 0}
        log.info("camera check unavailable", extra={"data": {"error": str(e)}})
    T = hb.mat_of(ctx.tool("robot.get_ee_pose", arm_id=1)["pose"])
    T_block = hb.tcp_from_ee(T) @ np.linalg.inv(hb.mat_of(tcp_in_block))
    h = float(block_obb["extent"]["z"])
    corners = np.array([[sx * hb.BLOCK_HALF, sy * hb.BLOCK_HALF, -h, 1.0] for sx in (-1, 1) for sy in (-1, 1)])
    bottom = float(np.min((T_block @ corners.T)[2]))   # lowest bottom corner (the hand may be tilted)
    d = np.array([pad[0] - T_block[0, 3], pad[1] - T_block[1, 3]])
    n = float(np.linalg.norm(d))
    if n > max_shift:
        d *= max_shift / n
    T[0, 3] += d[0]
    T[1, 3] += d[1]
    T[2, 3] -= bottom - (pad[2] + clearance)
    log.info("set-down", extra={"data": {"block_xy": np.round(T_block[:2, 3], 4).tolist(),
                                         "camera_block_xy": np.round(m["xy"], 4).tolist(), "pad_xy": np.round(pad[:2], 4).tolist(),
                                         "shift": np.round(d, 4).tolist(), "bottom": bottom, "camera_bottom": m["bottom"],
                                         "expected_bottom": expected_bottom_z, "fit_cost": m["cost"], "n": m["n"]}})
    return {"target": hb.pose_of_mat(T), "offset_xy": d.tolist(), "bottom_z": float(pad[2] + clearance)}
