"""Generated from build/ (see build/build.py)."""
from __future__ import annotations
# shared helpers (copied into each script dir by the build)
import numpy as np

def q_wxyz_to_R(w, x, y, z):
    n = (w*w + x*x + y*y + z*z) ** 0.5
    w, x, y, z = w/n, x/n, y/n, z/n
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
        [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
        [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])

def R_to_q_wxyz(R):
    t = np.trace(R)
    if t > 0:
        s = 0.5 / np.sqrt(t + 1.0); w = 0.25 / s
        x = (R[2,1]-R[1,2])*s; y = (R[0,2]-R[2,0])*s; z = (R[1,0]-R[0,1])*s
    elif R[0,0] > R[1,1] and R[0,0] > R[2,2]:
        s = 2.0*np.sqrt(1.0+R[0,0]-R[1,1]-R[2,2]); w = (R[2,1]-R[1,2])/s
        x = 0.25*s; y = (R[0,1]+R[1,0])/s; z = (R[0,2]+R[2,0])/s
    elif R[1,1] > R[2,2]:
        s = 2.0*np.sqrt(1.0+R[1,1]-R[0,0]-R[2,2]); w = (R[0,2]-R[2,0])/s
        x = (R[0,1]+R[1,0])/s; y = 0.25*s; z = (R[1,2]+R[2,1])/s
    else:
        s = 2.0*np.sqrt(1.0+R[2,2]-R[0,0]-R[1,1]); w = (R[1,0]-R[0,1])/s
        x = (R[0,2]+R[2,0])/s; y = (R[1,2]+R[2,1])/s; z = 0.25*s
    q = np.array([w, x, y, z]); q /= np.linalg.norm(q)
    if q[0] < 0: q = -q
    return [float(v) for v in q]

def pose(p, q):
    return {"position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])},
            "rotation": {"w": q[0], "x": q[1], "y": q[2], "z": q[3]}}

def pose_p(d):
    p = d.get("pose", d)["position"]
    return np.array([p["x"], p["y"], p["z"]], float)

import logging
from typing import TypedDict
from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    used: int
    pose: dict
    frames: int


def run(ctx: NodeContext, arm_id: int, candidates: list, label: str = "move") -> Output:
    """Move the arm to the first candidate end pose RoboTwin's planner can reach.

    Candidates are ordered best first. Each is checked with robot.plan_to_pose
    (nothing moves); the first reachable one is executed with robot.go_to_pose.
    A go_to_pose that still fails falls through to the next candidate.
    """
    tried = []
    for i, p in enumerate(candidates):
        try:
            chk = ctx.tool("robot.plan_to_pose", arm_id=arm_id, pose=p)
        except Exception as e:  # noqa: BLE001
            chk = {"reachable": False, "error": str(e)}
        if not (isinstance(chk, dict) and chk.get("reachable")):
            tried.append({"i": i, "reachable": False})
            continue
        try:
            res = ctx.tool("robot.go_to_pose", arm_id=arm_id, pose=p)
        except Exception as e:  # noqa: BLE001
            tried.append({"i": i, "exec_error": str(e)[:200]})
            continue
        logger.info(label, extra={"data": {"used": i, "tried": tried, "frames_total": res.get("frames_total")}})
        return {"used": i, "pose": p, "frames": int(res.get("frames", 0) or 0)}
    raise RuntimeError(f"{label}: none of {len(candidates)} candidate poses reachable for arm {arm_id}: {tried}")
