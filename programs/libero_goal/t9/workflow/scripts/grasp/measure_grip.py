"""Measure the jaw opening after a close from the two measured finger joints (the arm state's
gripper_fraction reads 0 whenever the jaws are commanded closed, so it cannot tell). A hand closed
on nothing reads ~0 m; on the neck the jaws stay apart by about the neck's width (~15 mm)."""

from typing import TypedDict

from gap import NodeContext


class Output(TypedDict):
    fraction: float
    width_m: float
    fingers: list
    held: bool


def run(ctx: NodeContext, min_width_m: float = 0.006, max_width_m: float = 0.06) -> Output:
    obs = ctx.tool("robot.get_observation")
    arm = obs["arms"][0]
    f = float(arm.get("gripper_fraction", 0.0))
    prop = arm.get("proprio_state")
    prop = [] if prop is None else list(prop)
    fingers = [float(v) for v in prop[-2:]]
    width = float(fingers[0] - fingers[1]) if len(fingers) == 2 else 0.0
    return {"fraction": f, "width_m": width, "fingers": fingers, "held": bool(min_width_m < width < max_width_m)}
