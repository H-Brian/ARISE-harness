"""Close the jaws on the handle and report the jaw opening (a closed-on-nothing jaw reads ~0)."""
from typing import TypedDict
from gap import NodeContext


class Output(TypedDict):
    gripper_fraction: float


def run(ctx: NodeContext, settle_steps: int = 12) -> Output:
    ctx.tool("robot.close_gripper", settle_steps=int(settle_steps))
    return {"gripper_fraction": float(ctx.tool("robot.get_gripper")["position"])}
