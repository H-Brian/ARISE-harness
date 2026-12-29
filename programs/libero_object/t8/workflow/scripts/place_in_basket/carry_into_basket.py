"""Carry the held pudding over the perceived basket centre at a height that clears
the perceived rim, then descend straight down inside the walls."""
import logging
from typing import TypedDict

from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    place_position: dict


def run(ctx: NodeContext, basket_center: dict, basket_top_z: float, held_hang: float = 0.02,
        rim_clearance: float = 0.04, release_below_rim: float = 0.03, tolerance: float = 0.015) -> Output:
    # Heights are planned for the pinch point (TCP) and the held box hanging below it, then
    # converted to the hand-frame pose the connector servoes.
    tcp = abs(float(ctx.tool("robot.describe_arm")["tcp_offset"]["z"]))
    ee = ctx.tool("robot.get_ee_pose")["pose"]
    rot = ee["rotation"]
    carry_z = max(float(ee["position"]["z"]), basket_top_z + rim_clearance + held_hang + tcp)
    bx, by = float(basket_center["x"]), float(basket_center["y"])
    ctx.tool("robot.go_to_pose",
             pose={"position": {"x": bx, "y": by, "z": carry_z}, "rotation": rot}, tolerance=float(tolerance))
    rz = basket_top_z - release_below_rim + tcp
    ctx.tool("robot.go_to_pose",
             pose={"position": {"x": bx, "y": by, "z": rz}, "rotation": rot}, tolerance=float(tolerance))
    p = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    log.info("carry", extra={"data": {"reached": [p["x"], p["y"], p["z"]], "carry_z": carry_z, "release_z": rz}})
    return {"place_position": {"x": bx, "y": by, "z": rz}}
