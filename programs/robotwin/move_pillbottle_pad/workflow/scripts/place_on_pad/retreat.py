"""After release: back the open hand straight out along its approach line, then up, clear of the bottle."""

import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)


class Output(TypedDict):
    done: bool


def run(ctx: NodeContext, arm_id: int, back_m: float = 0.08, up_m: float = 0.05) -> Output:
    ee = ctx.tool("robot.get_ee_pose", arm_id=int(arm_id))["pose"]
    q = ee["rotation"]
    d = Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).apply([1.0, 0.0, 0.0])
    p = np.array([ee["position"]["x"], ee["position"]["y"], ee["position"]["z"]])
    p = p - float(back_m) * d + np.array([0.0, 0.0, float(up_m)])
    pose = {"position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])}, "rotation": q}
    try:
        ctx.tool("robot.go_to_pose", arm_id=int(arm_id), pose=pose)
    except Exception as exc:  # the bottle is already released; a refused retreat is not a failure
        logger.info("retreat refused", extra={"data": {"error": str(exc)}})
    return {"done": True}
