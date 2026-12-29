"""Lift the hand straight up from where it is now, keeping its orientation."""

from typing import TypedDict

from gap import NodeContext


class Output(TypedDict):
    reached: dict


def run(ctx: NodeContext, z: float) -> Output:
    ee = ctx.tool("robot.get_ee_pose")["pose"]
    pose = {"position": {"x": ee["position"]["x"], "y": ee["position"]["y"], "z": float(z)}, "rotation": ee["rotation"]}
    ctx.tool("robot.go_to_pose_cartesian", pose=pose)
    return {"reached": ctx.tool("robot.get_ee_pose")["pose"]}
