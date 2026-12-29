"""Open the jaws over the plate (hand held still), then back straight up off the rim."""
from typing import TypedDict
import numpy as np


class Output(TypedDict):
    done: bool


def run(ctx, open_steps: int = 6, retreat_dz: float = 0.05, retreat_steps: int = 6) -> Output:
    ee = ctx.tool("robot.get_ee_pose")["pose"]
    hold = np.array([ee["position"][k] for k in "xyz"])
    for i in range(open_steps + retreat_steps):
        cur = ctx.tool("robot.get_ee_pose")["pose"]
        tgt = hold + (np.array([0, 0, retreat_dz]) if i >= open_steps else 0.0)
        e = tgt - np.array([cur["position"][k] for k in "xyz"])
        c = np.clip(3.0 * e / 0.05, -1, 1)
        ctx.tool("sim.apply_policy_action", action=[float(c[0]), float(c[1]), float(c[2]), 0.0, 0.0, 0.0, -1.0])
    return {"done": True}
