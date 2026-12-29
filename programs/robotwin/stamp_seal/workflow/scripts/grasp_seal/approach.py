"""Reach the seal: pre-grasp, then straight down to the grasp, verified.

Candidates are tried in order. One is taken only if the planner can reach its
pre-grasp and at least one of its hovers over the target (the carry keeps the
grasp's pitch, so a grasp whose hand cannot then reach the target is useless).
Every motion is checked against the hand's own pose reading: RoboTwin's
planner can return a plan whose execution ends centimetres off near the edge
of the workspace. A miss at the pre-grasp moves on to the next candidate; a
miss at the grasp returns to the pre-grasp's joints first. The joints at the
pre-grasp are returned so the lift can retrace the descent in joint space.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    grasp_pose: dict[str, Any]
    pre_joints: list
    pitch: float
    yaw: float
    tried: list


def plan_ok(ctx: NodeContext, pose: dict[str, Any], arm_id: int) -> bool:
    try:
        r = ctx.tool("robot.plan_to_pose", pose=pose, arm_id=int(arm_id))
    except Exception:
        return False
    if isinstance(r, dict):
        for k in ("reachable", "success", "feasible", "ok"):
            if k in r:
                return bool(r[k])
    return True


def pose_error(ctx: NodeContext, pose: dict[str, Any], arm_id: int) -> tuple[float, float]:
    ee = ctx.tool("robot.get_ee_pose", arm_id=int(arm_id))["pose"]
    p = np.array([ee["position"][k] for k in "xyz"]) - np.array([pose["position"][k] for k in "xyz"])
    qa, qb = ee["rotation"], pose["rotation"]
    ra = Rotation.from_quat([qa["x"], qa["y"], qa["z"], qa["w"]])
    rb = Rotation.from_quat([qb["x"], qb["y"], qb["z"], qb["w"]])
    return float(np.linalg.norm(p)), float(np.degrees((ra.inv() * rb).magnitude()))


def go(ctx: NodeContext, pose: dict[str, Any], arm_id: int, tol_m: float, tol_deg: float,
       retries: int = 1) -> tuple[bool, str]:
    why = ""
    for _ in range(retries + 1):
        try:
            ctx.tool("robot.go_to_pose", pose=pose, arm_id=int(arm_id))
        except Exception as e:
            why = f"plan failed: {str(e)[:80]}"
            continue
        e_m, e_deg = pose_error(ctx, pose, arm_id)
        if e_m <= tol_m and e_deg <= tol_deg:
            return True, f"arrived {e_m * 1000:.1f} mm {e_deg:.1f} deg"
        why = f"missed by {e_m * 1000:.1f} mm {e_deg:.1f} deg"
    return False, why


def run(ctx: NodeContext, candidates: list, arm_id: int, tol_m: float = 0.004, tol_deg: float = 3.0,
        max_frames_used: int = 230) -> Output:
    tried = []
    for c in candidates:
        rec = {"pitch": c["pitch"], "yaw": c["yaw"], "above": c["above"]}
        tried.append(rec)
        frames = ctx.tool("robot.get_frame_count").get("frames", 0)
        if frames > max_frames_used:
            rec["why"] = f"frame budget: {frames} used"
            break
        if not plan_ok(ctx, c["pre_pose"], arm_id):
            rec["why"] = "pre-grasp unreachable"
            continue
        if not any(plan_ok(ctx, h, arm_id) for h in c["hover_poses"]):
            rec["why"] = "no reachable hover over the target"
            continue
        ok, why = go(ctx, c["pre_pose"], arm_id, tol_m, tol_deg)
        rec["pre"] = why
        if not ok:
            continue
        pre_joints = list(ctx.tool("robot.get_joint_state", arm_id=int(arm_id))["positions"])
        ok, why = go(ctx, c["grasp_pose"], arm_id, tol_m, tol_deg, retries=0)
        rec["grasp"] = why
        if not ok:
            ctx.tool("robot.move_to_joints", joint_config=pre_joints, arm_id=int(arm_id))
            continue
        log.info("approach", extra={"data": {"tried": tried}})
        return {"grasp_pose": c["grasp_pose"], "pre_joints": pre_joints, "pitch": c["pitch"],
                "yaw": c["yaw"], "tried": tried}
    raise RuntimeError(f"approach: no candidate reached the seal: {tried}")
