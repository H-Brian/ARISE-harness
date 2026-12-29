"""Capture one observation (agentview + wrist RGB-D, arm state) for perception."""
from typing import Any, TypedDict

from gap import NodeContext


class Output(TypedDict):
    observation: Any


def run(ctx: NodeContext) -> Output:
    return {"observation": ctx.tool("robot.get_observation")}
