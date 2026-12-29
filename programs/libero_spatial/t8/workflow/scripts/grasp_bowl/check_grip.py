"""Read the measured jaw opening after close: fully shut means the rim was missed.

robot.get_gripper and the observation's gripper_fraction echo the last
command (0.0 right after a close), so the measured jaw width is read from the
two finger joints at the end of the arm's proprio_state.
"""
import logging
from typing import TypedDict
import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    held: str
    fraction: float


def run(ctx: NodeContext, min_width_m: float = 0.003) -> Output:
    obs = ctx.tool("robot.get_observation")
    arm = obs["arms"][0]
    ps = np.asarray(arm.get("proprio_state", []), dtype=float).ravel()
    width = float(ps[-2] - ps[-1]) if len(ps) >= 2 else -1.0
    log.info("grip", extra={"data": {"width_m": width, "fraction_cmd": float(arm.get("gripper_fraction", -1))}})
    if width <= min_width_m:
        raise RuntimeError(f"MISSED: jaw width {width:.4f} m (<= {min_width_m}) - rim not between the fingers")
    return {"held": "held", "fraction": width}
