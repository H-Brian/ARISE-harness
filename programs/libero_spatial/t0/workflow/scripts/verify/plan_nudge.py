"""Poses for an in-place correction: the jaws (re-closed on the wall where they released it)
lift the bowl a little, shift it by the measured bowl-to-plate error, and set it down again."""
from typing import TypedDict

from gap import NodeContext


class Output(TypedDict):
    up_pose: dict
    over_pose: dict
    down_pose: dict


def run(ctx: NodeContext, correction: dict, lift_m: float = 0.025, press_m: float = 0.004) -> Output:
    cur = ctx.tool("robot.get_ee_pose")
    cur = cur.get("pose", cur)
    p, q = cur["position"], cur["rotation"]

    def P(dx, dy, dz):
        return {"position": {"x": p["x"] + dx, "y": p["y"] + dy, "z": p["z"] + dz}, "rotation": dict(q)}
    cx, cy = float(correction["x"]), float(correction["y"])
    return {"up_pose": P(0.0, 0.0, lift_m), "over_pose": P(cx, cy, lift_m), "down_pose": P(cx, cy, -press_m)}
