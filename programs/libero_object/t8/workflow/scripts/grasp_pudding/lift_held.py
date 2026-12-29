"""Straight-up lift of the held object to the carry height (keeps the wrist rotation)."""
import logging
from typing import TypedDict

from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    lifted_z: float
    gripper_fraction: float


def run(ctx: NodeContext, carry_z: float = 0.30, tolerance: float = 0.015) -> Output:
    ee = ctx.tool("robot.get_ee_pose")["pose"]
    p = ee["position"]
    ctx.tool("robot.go_to_pose",
             pose={"position": {"x": p["x"], "y": p["y"], "z": float(carry_z)}, "rotation": ee["rotation"]},
             tolerance=float(tolerance))
    g = ctx.tool("robot.get_gripper")
    frac = float(g.get("open_fraction", g.get("fraction", -1.0))) if isinstance(g, dict) else float(g)
    q = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    log.info("lift", extra={"data": {"z": q["z"], "gripper": g}})
    return {"lifted_z": float(q["z"]), "gripper_fraction": frac}
