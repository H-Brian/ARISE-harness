"""Before carrying a bread to the basket, make sure the other hand is not parked over it.

After what was meant to be the last bread the placing arm stays above the basket; if a bread turns
out to be still on the table (it bounced out, or a second one was hidden), the other arm must not
fly into it. Robot state only: the other arm's TCP within ``clear_radius_m`` of the basket in the
table plane sends it home first.
"""

from __future__ import annotations

import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    frames: int


def run(ctx: NodeContext, arm_id: int, place_x: float, place_y: float, clear_radius_m: float = 0.2) -> Output:
    other = 1 - int(arm_id)
    p = ctx.tool("robot.get_tcp_pose", arm_id=other)["pose"]["position"]
    if float(np.hypot(p["x"] - place_x, p["y"] - place_y)) > clear_radius_m:
        return {"frames": 0}
    logger.info("other arm above the basket; sending it home")
    return {"frames": int(ctx.tool("robot.go_home", arm_id=other).get("frames", 0))}
