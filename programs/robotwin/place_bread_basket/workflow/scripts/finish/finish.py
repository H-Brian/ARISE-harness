"""End of the task: both hands open (the success check needs it) and the frame count."""

from __future__ import annotations

import logging
from typing import TypedDict

from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    frames: int


def run(ctx: NodeContext) -> Output:
    for arm in (0, 1):
        g = ctx.tool("robot.get_gripper", arm_id=arm)
        if float(g.get("position", g.get("fraction", 1.0))) <= 0.8:
            ctx.tool("robot.open_gripper", arm_id=arm)
    f = ctx.tool("robot.get_frame_count")
    logger.info("finish", extra={"data": f})
    return {"frames": int(f["frames"])}
