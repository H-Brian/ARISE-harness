"""Plan the right arm's grasp of the presented block from what the cameras see now.

The block hangs in the left gripper, so its pose is re-measured: red points below the left fingers
give its centre, heading and bottom. The right jaw heading snaps to the measured face normal nearest
the planned heading; the gripper centre goes on the block's axis ``grip_above_bottom`` above its
bottom. Pitches are tried until stand-off and grasp both plan.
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
    pregrasp: Se3Pose
    grasp: Se3Pose
    lift: Se3Pose
    block_pose: Se3Pose


def run(ctx: NodeContext, observation: dict, block_obb: OrientedBoundingBox, handover_center: list,
        right_heading: float, right_pitch: float, grip_above_bottom: float = 0.12, standoff: float = 0.08,
        lift: float = 0.08) -> Output:
    half_h = float(block_obb["extent"]["z"])
    bottom_nom = float(handover_center[2]) - half_h
    m = hb.measure_block(observation, bottom_nom - 0.03, bottom_nom + 0.11, yaw_hint=right_heading % (np.pi / 2))
    bottom = m["bottom"] if abs(m["bottom"] - bottom_nom) < 0.04 else bottom_nom
    # face normal nearest the planned heading
    k = np.round((right_heading - m["yaw"]) / (np.pi / 2))
    heading = m["yaw"] + k * np.pi / 2
    T_block = hb.block_mat([m["xy"][0], m["xy"][1], bottom + half_h], m["yaw"])
    log.info("presented block", extra={"data": {"xy": [float(m["xy"][0]), float(m["xy"][1])], "bottom": bottom,
                                                "bottom_nominal": bottom_nom, "yaw_deg": float(np.rad2deg(m["yaw"])),
                                                "fit_cost": m["cost"], "n": m["n"],
                                                "heading_deg": float(np.rad2deg(heading))}})
    pitches = [right_pitch] + [p for p in (0.0, 25.0, 45.0) if p != right_pitch]
    tried = []
    for pitch in pitches:
        T_tcp = np.eye(4)
        T_tcp[:3, :3] = hb.approach_frame(heading, pitch)
        T_tcp[:3, 3] = [m["xy"][0], m["xy"][1], bottom + grip_above_bottom]
        T_pre = hb.ee_from_tcp(T_tcp, back=standoff)
        T_g = hb.ee_from_tcp(T_tcp)
        ok = hb.reachable(ctx, 1, T_pre) and hb.reachable(ctx, 1, T_g)
        tried.append([pitch, ok])
        if ok:
            T_lift = T_g.copy()
            T_lift[2, 3] += lift
            return {"pregrasp": hb.pose_of_mat(T_pre), "grasp": hb.pose_of_mat(T_g), "lift": hb.pose_of_mat(T_lift),
                    "block_pose": hb.pose_of_mat(T_block)}
    raise RuntimeError(f"right grasp unreachable at block {np.round(m['xy'], 3).tolist()} heading "
                       f"{np.rad2deg(heading):.0f}: {tried}")
