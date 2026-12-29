"""Bring the open left gripper around the block: stand-off, then a straight orientation-locked approach.

Far out to the left the drives settle a few degrees off the planned wrist orientation at the
stand-off; a planner path that then re-orients, or arcs, on the way in sweeps the fingers through
the block and knocks it over. So the approach keeps the orientation the hand actually has and moves
straight along its own approach axis by the stand-off distance (RoboTwin's constraint_pose holds
the orientation and the two cross axes along the path; failing that, the orientation only). If that straight approach cannot be planned the hand backs off upward and the next
grasp candidate is tried; an unconstrained approach is never used next to the block. Returns the
lift pose and the gripper centre in the block frame as actually reached.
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
HOLD_ORIENTATION = [1, 1, 1, 0, 0, 0]
ALONG_APPROACH = [1, 1, 1, 0, 1, 1]   # held: rotation and the end pose's y, z; free: its x (the approach axis)


class Output(TypedDict):
    lift: Se3Pose
    tcp_in_block: Se3Pose
    candidate: str


def _go(ctx, pose, constraint=None, attempts=2):
    for i in range(attempts):
        try:
            if constraint is None:
                return ctx.tool("robot.go_to_pose", arm_id=0, pose=pose)
            return ctx.tool("robot.go_to_pose", arm_id=0, pose=pose, constraint=constraint)
        except Exception as e:  # nothing moved
            log.info("plan failed", extra={"data": {"constrained": constraint is not None, "attempt": i, "error": repr(e)[:200]}})
    return None


def run(ctx: NodeContext, candidates: list, block_obb: OrientedBoundingBox, lift: float = 0.10,
        standoff: float = 0.08, max_pos_err: float = 0.008, max_rot_err_deg: float = 4.0) -> Output:
    c = hb.vec(block_obb["center"])
    R = hb.rot_of(block_obb["orientation"])
    T_block = hb.block_mat(c, float(np.arctan2(R[1, 0], R[0, 0])))
    for k, cand in enumerate(candidates):
        if k > 0:  # back off upward before moving round to another face
            T_up = hb.mat_of(ctx.tool("robot.get_ee_pose", arm_id=0)["pose"])
            T_up[2, 3] += 0.10
            _go(ctx, hb.pose_of_mat(T_up), HOLD_ORIENTATION, 1) or _go(ctx, hb.pose_of_mat(T_up))
            T_pre_up = hb.mat_of(cand["pregrasp"])
            T_pre_up[2, 3] += 0.10
            if _go(ctx, hb.pose_of_mat(T_pre_up)) is None:
                continue
            if _go(ctx, cand["pregrasp"], HOLD_ORIENTATION) is None and _go(ctx, cand["pregrasp"]) is None:
                continue
        elif _go(ctx, cand["pregrasp"]) is None:
            continue
        T_now = hb.mat_of(ctx.tool("robot.get_ee_pose", arm_id=0)["pose"])
        T_plan = hb.mat_of(cand["pregrasp"])
        rot_err = float(np.degrees(np.arccos(np.clip((np.trace(T_now[:3, :3].T @ T_plan[:3, :3]) - 1) / 2, -1, 1))))
        pos_err = float(np.linalg.norm(T_now[:3, 3] - T_plan[:3, 3]))
        settled = pos_err <= max_pos_err and rot_err <= max_rot_err_deg
        r = None
        if settled or k == len(candidates) - 1:  # the last candidate is tried anyway
            # straight in along the hand's own approach axis, with the orientation it has
            T_g = T_now.copy()
            T_g[:3, 3] = T_now[:3, 3] + standoff * T_now[:3, 0]
            r = _go(ctx, hb.pose_of_mat(T_g), ALONG_APPROACH, 1) or _go(ctx, hb.pose_of_mat(T_g), HOLD_ORIENTATION)
        log.info("approach", extra={"data": {"candidate": cand["name"], "standoff_pos_err": pos_err,
                                             "standoff_rot_err_deg": rot_err, "approached": r is not None}})
        if r is None:
            continue
        T_tcp = hb.tcp_from_ee(hb.mat_of(ctx.tool("robot.get_ee_pose", arm_id=0)["pose"]))
        T_lift = hb.ee_from_tcp(T_tcp)
        T_lift[2, 3] += lift
        return {"lift": hb.pose_of_mat(T_lift), "tcp_in_block": hb.pose_of_mat(np.linalg.inv(T_block) @ T_tcp),
                "candidate": cand["name"]}
    raise RuntimeError(f"no straight approach onto the block from any of {len(candidates)} grasp candidates")
