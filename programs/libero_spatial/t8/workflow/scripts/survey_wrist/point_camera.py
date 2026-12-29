"""Survey view with the wrist camera (adapted pointing-wrist-cameras point_camera).

Used only when the target bowl is outside the agentview frame (the reset can
push it past the camera's right edge, y > ~0.42 m). The hand keeps its
top-down rotation and is raised over ``look_at`` so the downward-looking wrist
camera (37 deg half field of view) covers the table strip beyond the agentview
edge; after the move the arm is let settle and a fresh observation is returned.
"""
import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    observation: dict
    tcp_pose: dict
    camera_pose: dict
    position_error_m: float
    in_view: bool


def run(ctx: NodeContext, look_at: list = (0.58, 0.45), height: float = 0.40, settle_steps: int = 3,
        camera_name: str = "robot0_eye_in_hand", tolerance: float = 0.015) -> Output:
    ee = ctx.tool("robot.get_ee_pose")["pose"]
    target = {"position": {"x": float(look_at[0]), "y": float(look_at[1]), "z": float(height)},
              "rotation": ee["rotation"]}
    ctx.tool("robot.go_to_pose", pose=target, tolerance=float(tolerance))
    ctx.tool("robot.wait_steps", steps=int(settle_steps))
    obs = ctx.tool("robot.get_observation")
    got = ctx.tool("robot.get_ee_pose")["pose"]
    err = float(np.linalg.norm([got["position"][k] - target["position"][k] for k in ("x", "y", "z")]))
    cams = obs["cameras"] if isinstance(obs["cameras"], list) else list(obs["cameras"].values())
    cam = next(c for c in cams if c.get("name") == camera_name)
    log.info("survey", extra={"data": {"tcp": got["position"], "cam": cam["pose"]["position"], "err": err}})
    return {"observation": obs, "tcp_pose": got, "camera_pose": cam["pose"], "position_error_m": err, "in_view": True}
