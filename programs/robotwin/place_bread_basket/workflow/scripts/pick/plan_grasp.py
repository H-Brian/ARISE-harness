"""Top-down grasp poses for one bread, from its perceived footprint.

The jaws of the aloha-agilex hand close along its end frame's +y; pointing the
fingers straight down (+x = -z world), +y is turned onto the bread's short
horizontal axis so the hand closes across the narrow side. Of the two jaw
directions that do this, the one nearer ``ref_yaw`` (the jaw direction the hand
has now; by default its start orientation, +y along -x world) is taken, so the
wrist turns as little as possible.

Heights are measured from the table (z = 0.74 m): the gripper centre (TCP)
goes to ``grasp_frac`` of the bread's height (never lower than
``min_tcp_above_table_m``), approaches from ``approach_m`` above the bread's
top and lifts to ``carry_tcp_z`` for the transport.
"""

from __future__ import annotations

import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext

logger = logging.getLogger(__name__)
TABLE_Z = 0.74


class Output(TypedDict):
    close_yaw: float
    pre_tcp: list
    grasp_tcp: list
    lift_tcp: list
    grasp_height_m: float
    bread_height_m: float


def _wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def run(ctx: NodeContext, target_x: float, target_y: float, target_yaw: float, target_height: float,
        arm_id: int, target_width: float = 0.0, ref_yaw: float = float(np.pi), grasp_frac: float = 0.5,
        min_tcp_above_table_m: float = 0.02, approach_m: float = 0.07,
        carry_tcp_z: float = 0.93) -> Output:
    h = float(target_height) if target_height > 0 else 0.05
    long_yaw = float(target_yaw)
    close = long_yaw + np.pi / 2
    if abs(_wrap(close - ref_yaw)) > np.pi / 2:
        close += np.pi
    close = _wrap(close)
    g = max(min_tcp_above_table_m, grasp_frac * h)
    x, y = float(target_x), float(target_y)
    out = {"close_yaw": close,
           "pre_tcp": [x, y, TABLE_Z + h + approach_m],
           "grasp_tcp": [x, y, TABLE_Z + g],
           "lift_tcp": [x, y, max(carry_tcp_z, TABLE_Z + h + 0.12)],
           "grasp_height_m": g, "bread_height_m": h}
    logger.info("plan_grasp", extra={"data": dict(out, arm_id=arm_id, width_m=target_width)})
    return out
