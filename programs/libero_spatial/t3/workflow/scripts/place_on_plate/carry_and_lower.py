"""Carry the held bowl over the plate centre, lower it until its base is just above the plate, release.

The hand-to-bowl offset measured at the grasp (offset, tcp height above the bowl base) is applied
to the plate centre, so the bowl - not the hand - ends up centred on the plate.
"""
import logging
from typing import TypedDict

from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    exit: str
    place_tcp: dict


def run(ctx: NodeContext, plate_center: dict, plate_top_z: float, offset: dict, tcp_z: float,
        bowl_base_z: float, release_gap: float = 0.012, open_steps: int = 12,
        retreat: float = 0.06) -> Output:
    ee = ctx.tool("robot.get_ee_pose")["pose"]
    rot = ee["rotation"]
    tcp_above_base = tcp_z - bowl_base_z
    x = plate_center["x"] + offset["x"]
    y = plate_center["y"] + offset["y"]
    z_place = plate_top_z + tcp_above_base + release_gap
    ctx.tool("robot.go_to_pose", pose={"position": {"x": x, "y": y, "z": ee["position"]["z"]},
                                       "rotation": rot}, tolerance=0.01, max_steps=60)
    ctx.tool("robot.go_to_pose", pose={"position": {"x": x, "y": y, "z": z_place}, "rotation": rot},
             tolerance=0.006, max_steps=40)
    ctx.tool("robot.open_gripper", settle_steps=open_steps)
    ctx.tool("robot.go_to_pose", pose={"position": {"x": x, "y": y, "z": z_place + retreat},
                                       "rotation": rot}, tolerance=0.02, max_steps=20)
    out = {"exit": "released", "place_tcp": {"x": x, "y": y, "z": z_place}}
    log.info("place", extra={"data": out})
    return out
