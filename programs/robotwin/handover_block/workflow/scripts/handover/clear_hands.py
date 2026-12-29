"""After the release: left arm home and right arm up with the block, together when they can be.

One RoboTwin move(left, right) does both; when the planner finds no joint path for the pair, the
right lift (orientation held) and the left homing are planned one after the other instead.
"""
from __future__ import annotations

import logging
from typing import TypedDict

from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    together: bool


def run(ctx: NodeContext, left_home: dict, right_lift: dict) -> Output:
    try:
        ctx.tool("robot.move_arms", left_pose=left_home, right_pose=right_lift)
        return {"together": True}
    except Exception as e:  # nothing moved
        log.info("joint move failed", extra={"data": {"error": repr(e)[:300]}})
    for c in ([1, 1, 1, 0, 0, 0], None, None):
        try:
            if c is None:
                ctx.tool("robot.go_to_pose", arm_id=1, pose=right_lift)
            else:
                ctx.tool("robot.go_to_pose", arm_id=1, pose=right_lift, constraint=c)
            break
        except Exception as e:
            log.info("right lift failed", extra={"data": {"constraint": c, "error": repr(e)[:300]}})
    else:
        raise RuntimeError("right arm could not lift the block after the handover")
    for _ in range(2):
        try:
            ctx.tool("robot.go_home", arm_id=0)
            break
        except Exception as e:  # the left arm only has to be out of the way
            log.info("left home failed", extra={"data": {"error": repr(e)[:300]}})
    return {"together": False}
