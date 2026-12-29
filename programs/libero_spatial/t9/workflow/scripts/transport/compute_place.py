"""Lift, carry and lower poses that put the held bowl's base onto the plate.

The TCP keeps the offset it had from the bowl centre at the grasp, so the bowl
centre lands on the plate's rim centre. The lowered TCP height puts the bowl's
base ``clearance_m`` above the plate's rim top (both perceived), using how far
above the bowl base the pads closed.
"""
import logging
from typing import Any, TypedDict

from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    lift_pose: dict
    above_pose: dict
    place_pose: dict


def run(ctx: NodeContext, grasp_pose: Any, rim_offset: Any, grip_above_bottom_m: float, plate_center: Any,
        finger_drop_m: float = 0.107, lift_m: float = 0.05, clearance_m: float = 0.01,
        above_m: float = 0.05) -> Output:
    rot = ctx.tool("robot.get_ee_pose")["pose"]["rotation"]
    g = grasp_pose["position"]
    lift = {"position": {"x": g["x"], "y": g["y"], "z": g["z"] + lift_m}, "rotation": rot}
    px = float(plate_center["x"]) + float(rim_offset["x"])
    py = float(plate_center["y"]) + float(rim_offset["y"])
    ee_z = float(plate_center["z"]) + clearance_m + float(grip_above_bottom_m) + finger_drop_m
    place = {"position": {"x": px, "y": py, "z": ee_z}, "rotation": rot}
    above = {"position": {"x": px, "y": py, "z": max(ee_z + above_m, lift["position"]["z"])}, "rotation": rot}
    out = {"lift_pose": lift, "above_pose": above, "place_pose": place}
    log.info("place_poses", extra={"data": out})
    return out
