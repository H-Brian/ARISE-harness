"""Send the arm that just placed back to its start pose, clear of the basket and the head camera.

After the last bread the arm stays where the retreat left it, above the basket: nothing is left to
look at or reach on the table, and the walk home would cost some 35 of the episode's 700 frames.
"""

from __future__ import annotations

import logging
from typing import TypedDict

from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    frames: int


def run(ctx: NodeContext, arm_id: int, breads_left_before: int = 2) -> Output:
    if int(breads_left_before) <= 1:
        return {"frames": 0}
    r = ctx.tool("robot.go_home", arm_id=int(arm_id))
    return {"frames": int(r.get("frames", 0))}
