"""Move one arm's gripper centre (TCP) to a point with the fingers pointing straight down.

RoboTwin's motion tools take the end pose, which sits 0.12 m behind the TCP
along the fingers; pointing down, that is 0.12 m straight above it. The jaw
axis (end frame +y) is turned to ``close_yaw`` in the table plane. RoboTwin's
planner is stochastic and now and then finds no path to a pose it reaches on
the next call, so each request is tried ``attempts`` times; then (when
``allow_flip``) the same TCP with the jaws turned half a turn, the same grasp
for a parallel jaw; then (``z_fallbacks``) the same point lower down - far from
the arm's base (y > 0) a top-down hand reaches the table but not 20 cm above
it; then the move is reported as failed.
"""

from __future__ import annotations

import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)
TCP_OFFSET = 0.12


class Output(TypedDict):
    tcp: list
    close_yaw: float
    frames: int
    error_m: float


def topdown_quat(close_yaw: float) -> dict:
    x = np.array([0.0, 0.0, -1.0])
    y = np.array([np.cos(close_yaw), np.sin(close_yaw), 0.0])
    z = np.cross(x, y)
    q = Rotation.from_matrix(np.column_stack([x, y, z])).as_quat()
    return {"w": float(q[3]), "x": float(q[0]), "y": float(q[1]), "z": float(q[2])}


def run(ctx: NodeContext, arm_id: int, tcp: list, close_yaw: float, allow_flip: bool = True,
        attempts: int = 2, z_fallbacks: list | None = None) -> Output:
    yaws = [close_yaw] * attempts + ([close_yaw + np.pi] * attempts if allow_flip else [])
    tries = [(yaw, 0.0) for yaw in yaws] + [(close_yaw, -abs(float(dz))) for dz in (z_fallbacks or [])]
    last_err = None
    for yaw, dz in tries:
        goal = [float(tcp[0]), float(tcp[1]), float(tcp[2]) + dz]
        pose = {"position": {"x": goal[0], "y": goal[1], "z": goal[2] + TCP_OFFSET},
                "rotation": topdown_quat(yaw)}
        try:
            res = ctx.tool("robot.go_to_pose", arm_id=int(arm_id), pose=pose)
        except Exception as exc:  # noqa: BLE001 - a failed plan moves nothing
            last_err = exc
            logger.warning("go_to_pose failed at yaw %.0f deg, z %.3f: %s", np.degrees(yaw), goal[2], exc)
            continue
        got = ctx.tool("robot.get_tcp_pose", arm_id=int(arm_id))["pose"]["position"]
        err = float(np.linalg.norm(np.array([got["x"], got["y"], got["z"]]) - np.asarray(goal, dtype=float)))
        if err > 0.02:
            logger.warning("TCP stopped %.3f m from target", err)
        yaw = float((yaw + np.pi) % (2 * np.pi) - np.pi)
        return {"tcp": [got["x"], got["y"], got["z"]], "close_yaw": yaw,
                "frames": int(res.get("frames", 0)), "error_m": err}
    raise RuntimeError(f"no plan to TCP {np.round(tcp, 3).tolist()} for arm {arm_id}: {last_err}")
