"""Capture one observation (all cameras + arm state) and expose it as a single field."""
from typing import Any, TypedDict

from gap import NodeContext


class Output(TypedDict):
    observation: dict


def run(ctx: NodeContext, settle_steps: int = 0) -> Output:
    if settle_steps > 0:
        ctx.tool("robot.wait_steps", n=int(settle_steps))
    obs: Any = ctx.tool("robot.get_observation")
    return {"observation": obs}
