"""Open the hand before the approach, unless it already is (it is after every release): 20 frames saved."""

from __future__ import annotations

import logging
from typing import TypedDict

from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    frames: int


def run(ctx: NodeContext, arm_id: int) -> Output:
    g = ctx.tool("robot.get_gripper", arm_id=int(arm_id))
    if float(g.get("position", g.get("fraction", 0.0))) >= 0.99:
        return {"frames": 0}
    return {"frames": int(ctx.tool("robot.open_gripper", arm_id=int(arm_id)).get("frames", 0))}
