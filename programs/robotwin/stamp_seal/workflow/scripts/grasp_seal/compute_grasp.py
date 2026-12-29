"""Candidate top-down grasps for the upright seal, in order of preference.

The end pose's +x points out through the fingers and the jaws close along its
+y. Pitching the start pose (+x forward) down about world x by `pitch` (90 =
straight down) keeps the jaws closing across world x and only tilts the
fingers forward; a yaw about world z turns the closing axis. Either way the
jaws close horizontally on the seal's vertical sides. The gripper centre (TCP)
sits 0.12 m along +x, so each end pose is its TCP target moved back 0.12 m
along +x. The TCP goes to the seal's axis, `grip_below_top_m` below its top
(never closer than `min_tcp_above_table_m` to the table).

Each candidate carries its pre-grasp (`above` over the grasp) and the hover
over the target the carry will need (the seal stays upright in the hand, so
the place keeps the grasp's pitch and may only turn about the vertical).
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)
TCP_OFFSET = 0.12


class Output(TypedDict):
    arm_id: int
    candidates: list
    tcp_grasp: list


def hand_rotation(pitch_deg: float, yaw_deg: float) -> Rotation:
    return Rotation.from_euler("z", yaw_deg, degrees=True) * Rotation.from_euler("x", -pitch_deg, degrees=True) \
        * Rotation.from_euler("z", 90, degrees=True)


def ee_pose(tcp: Any, r: Rotation) -> dict[str, Any]:
    p = np.asarray(tcp, dtype=float) - TCP_OFFSET * r.apply([1.0, 0.0, 0.0])
    x, y, z, w = r.as_quat()
    return {"position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])},
            "rotation": {"w": float(w), "x": float(x), "y": float(y), "z": float(z)}}


def run(ctx: NodeContext, seal_center: dict[str, float], seal_height_m: float, arm_id: int,
        target_center: dict[str, float], table_z: float = 0.74, grip_below_top_m: float = 0.025,
        min_tcp_above_table_m: float = 0.025, hover_above_target_m: float = 0.06,
        orientations: list | None = None, pre_above: list | None = None) -> Output:
    # (pitch, yaw): straight down first, then tilted forward, then turned
    orientations = orientations or [[90, 0], [75, 0], [60, 0], [90, 30], [90, -30], [75, 30], [75, -30],
                                    [60, 30], [60, -30], [45, 0]]
    pre_above = pre_above or [0.08, 0.05]
    z = table_z + max(seal_height_m - grip_below_top_m, min_tcp_above_table_m)
    tcp = np.array([seal_center["x"], seal_center["y"], z])
    hover = np.array([target_center["x"], target_center["y"], z + hover_above_target_m])
    cands = []
    for above in pre_above:
        for pitch, yaw in orientations:
            r = hand_rotation(pitch, yaw)
            cands.append({"pitch": float(pitch), "yaw": float(yaw), "above": float(above),
                          "pre_pose": ee_pose(tcp + [0, 0, above], r), "grasp_pose": ee_pose(tcp, r),
                          "hover_poses": [ee_pose(hover, Rotation.from_euler("z", d, degrees=True) * r)
                                          for d in (0, 30, -30, 60, -60)]})
    log.info("grasp", extra={"data": {"tcp": tcp.tolist(), "arm": arm_id, "n": len(cands)}})
    return {"arm_id": int(arm_id), "candidates": cands, "tcp_grasp": tcp.tolist()}
