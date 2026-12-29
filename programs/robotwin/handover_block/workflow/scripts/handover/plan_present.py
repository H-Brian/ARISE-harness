"""Choose where the left arm presents the block for the handover.

The block keeps hanging upright in the left gripper; the left arm carries it to a handover centre
``H`` with the left jaw heading ``phi_left``. A presentation is accepted only if the left arm can
reach it AND the right arm can reach a side grasp of the block's lower part from a free face (not
the face the left gripper comes from) - both checked with RoboTwin's planner, nothing moves.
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

CENTRES = [(-0.02, -0.02, 0.95), (0.0, 0.05, 0.93), (-0.04, 0.02, 0.95), (0.0, -0.06, 0.97)]
LEFT_HEADINGS_DEG = [0.0, 25.0, -20.0, 45.0]
RIGHT_PITCHES_DEG = [0.0, 25.0, 45.0]


class Output(TypedDict):
    present: Se3Pose
    left_retreat: Se3Pose
    right_heading: float
    right_pitch: float
    handover_center: list


def run(ctx: NodeContext, block_obb: OrientedBoundingBox, tcp_in_block: Se3Pose, right_grip_above_bottom: float = 0.12,
        standoff: float = 0.08, retreat: float = 0.08, max_plans: int = 30) -> Output:
    half_h = float(block_obb["extent"]["z"])
    T_bt = hb.mat_of(tcp_in_block)                # left gripper centre in the block frame
    a_blk = T_bt[:3, 0]
    head_in_block = float(np.arctan2(a_blk[1], a_blk[0]))
    plans = 0
    tried = []
    for H in CENTRES:
        for phi_l_deg in LEFT_HEADINGS_DEG:
            phi_l = np.deg2rad(phi_l_deg)
            beta = phi_l - head_in_block
            T_wb = hb.block_mat(H, beta)
            T_left = hb.ee_from_tcp(T_wb @ T_bt)
            plans += 1
            if not hb.reachable(ctx, 0, T_left):
                tried.append([list(H), phi_l_deg, "left_unreachable"])
                if plans >= max_plans:
                    break
                continue
            # right grasp below the left fingers, from the face opposite the left jaw (the right arm comes
            # from its own side and leaves the block's camera-facing front face in view) or the front face
            for phi_r in (phi_l + np.pi, phi_l + np.pi / 2):
                for pitch in RIGHT_PITCHES_DEG:
                    T_tcp = np.eye(4)
                    T_tcp[:3, :3] = hb.approach_frame(phi_r, pitch)
                    T_tcp[:3, 3] = [H[0], H[1], H[2] - half_h + right_grip_above_bottom]
                    plans += 2
                    ok = hb.reachable(ctx, 1, hb.ee_from_tcp(T_tcp, back=standoff)) and \
                        hb.reachable(ctx, 1, hb.ee_from_tcp(T_tcp))
                    tried.append([list(H), phi_l_deg, float(np.rad2deg(phi_r)), pitch, ok])
                    if ok:
                        log.info("handover", extra={"data": {"H": list(H), "phi_left": phi_l_deg,
                                                             "phi_right": float(np.rad2deg(phi_r)),
                                                             "pitch": pitch, "plans": plans}})
                        T_ret = T_left.copy()
                        T_ret[:3, 3] -= retreat * T_left[:3, 0]
                        T_ret[2, 3] += 0.02
                        return {"present": hb.pose_of_mat(T_left), "left_retreat": hb.pose_of_mat(T_ret),
                                "right_heading": float(phi_r),
                                "right_pitch": float(pitch), "handover_center": list(H)}
                    if plans >= max_plans:
                        break
                if plans >= max_plans:
                    break
            if plans >= max_plans:
                break
        if plans >= max_plans:
            break
    raise RuntimeError(f"no handover found after {plans} plans: {tried}")
