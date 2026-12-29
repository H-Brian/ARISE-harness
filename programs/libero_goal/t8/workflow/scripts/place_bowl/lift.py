"""Lift the closed hand straight up by `lift_m`, keeping the wrist orientation."""
from gap import NodeContext
from typing import TypedDict as _TD


class Output(_TD, total=False):
    pass



def run(ctx: NodeContext, lift_m: float = 0.08, max_steps: int = 40) -> Output:
    ee = ctx.tool("robot.get_ee_pose")["pose"]
    tgt = {"position": dict(ee["position"]), "rotation": ee["rotation"]}
    tgt["position"]["z"] = float(tgt["position"]["z"]) + lift_m
    ctx.tool("robot.go_to_pose", pose=tgt, max_steps=int(max_steps), tolerance=0.03)
    got = ctx.tool("robot.get_ee_pose")["pose"]
    return {"lifted": got, "gripper": ctx.tool("robot.get_gripper")}
