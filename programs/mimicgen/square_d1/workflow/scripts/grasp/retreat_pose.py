"""Open-handed retreat straight up after a missed grasp, so the hand is out of
the scene cameras' view of the nut before it is looked for again."""

from typing import Any, TypedDict

from gap import NodeContext


class Output(TypedDict):
    pose: dict[str, Any]


def run(ctx: NodeContext, rise_m: float = 0.12) -> Output:
    ee = ctx.tool("robot.get_ee_pose")["pose"]
    pose = {"position": dict(ee["position"]), "rotation": dict(ee["rotation"])}
    pose["position"]["z"] = float(pose["position"]["z"] + rise_m)
    return {"pose": pose}
