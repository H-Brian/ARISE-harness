"""Place poses that centre the held bowl over the perceived plate.

The bowl centre sits at a fixed offset from the TCP since the grasp
(``bowl_offset`` from plan_rim_grasp); the carry pose keeps the bowl bottom
above the cookie box and plate rim; the lower pose leaves the bowl bottom a
little above the plate floor so the release drops it onto the plate.
"""
import logging
from typing import TypedDict

from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    carry_pose: dict
    lower_pose: dict


def run(
    ctx: NodeContext,
    plate_obb: dict,
    bowl_offset: dict,
    grasp_pose: dict,
    support_z: float,
    carry_clearance_m: float = 0.07,   # bowl bottom above the surface while carrying
    release_gap_m: float = 0.012,      # bowl bottom above the plate floor at release
    plate_floor_m: float = 0.006,      # plate floor above the support surface
) -> Output:
    pc = plate_obb["center"]
    rot = grasp_pose["rotation"]
    # TCP height for which the held bowl's bottom is at a given height
    tcp_minus_bottom = float(grasp_pose["position"]["z"]) - support_z
    x = float(pc["x"]) - float(bowl_offset["x"])
    y = float(pc["y"]) - float(bowl_offset["y"])
    carry_z = support_z + carry_clearance_m + tcp_minus_bottom
    lower_z = support_z + plate_floor_m + release_gap_m + tcp_minus_bottom
    log.info("place", extra={"data": {"plate_c": [pc["x"], pc["y"]], "tcp_xy": [x, y], "carry_z": carry_z, "lower_z": lower_z}})
    return {
        "carry_pose": {"position": {"x": x, "y": y, "z": carry_z}, "rotation": dict(rot)},
        "lower_pose": {"position": {"x": x, "y": y, "z": lower_z}, "rotation": dict(rot)},
    }
