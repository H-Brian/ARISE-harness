"""Move the hand to a pose (joint-space IK servo, or a straight Cartesian line) and report where it got."""

from typing import TypedDict

from gap import NodeContext


class Output(TypedDict):
    reached: dict


def run(ctx: NodeContext, pose: dict, cartesian: bool = False) -> Output:
    if cartesian:
        ctx.tool("robot.go_to_pose_cartesian", pose=pose)
    else:
        ctx.tool("robot.go_to_pose", pose=pose)
    ee = ctx.tool("robot.get_ee_pose")
    return {"reached": ee["pose"]}
