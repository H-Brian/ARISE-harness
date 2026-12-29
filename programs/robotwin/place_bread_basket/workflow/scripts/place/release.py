"""Open the hand over the basket in two steps and let the bread settle before anything moves.

First the jaws ease off (``ease_fraction`` above the grip command) so the grip unloads without a
jolt; then they open fully, as the success check needs (> 0.8) and so the retreat cannot catch the
bread.
"""

from __future__ import annotations

import logging
from typing import TypedDict

from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    frames: int


def run(ctx: NodeContext, arm_id: int, grip_fraction: float = 0.0, ease_fraction: float = 0.25,
        settle_frames: int = 3) -> Output:
    frames = 0
    ease = min(1.0, float(grip_fraction) + ease_fraction)
    if ease < 0.9:
        frames += int(ctx.tool("robot.set_grip", arm_id=int(arm_id), fraction=ease).get("frames", 0))
    frames += int(ctx.tool("robot.open_gripper", arm_id=int(arm_id)).get("frames", 0))
    if settle_frames > 0:
        frames += int(ctx.tool("robot.wait_steps", frames=int(settle_frames)).get("frames", 0))
    return {"frames": frames}
