"""Hand pose that lands the held bowl on the plate's centre.

A rim grasp holds the bowl at one point of its wall, so the bowl hangs tilted about the tangent
line through the jaws (~30-40 deg): its bottom ends up much nearer the jaws than the rim centre.
The hand is therefore aimed `offset_scale` x (jaw->rim-centre offset) beyond the plate centre,
and lowered toward a pad height just above the plate; the lower move stops on contact.
"""
from typing import TypedDict
import logging

log = logging.getLogger(__name__)


class Output(TypedDict):
    above_pose: dict
    place_pose: dict


def run(ctx, plate_center: dict, plate_top_z: float, grasp_offset: dict, bowl_rim_z: float,
        ee_pose_at_grasp: dict, hang_along: float = 0.041, hang_lateral: float = -0.030, pad_clearance: float = 0.03,
        tcp_above_pads: float = 0.107, above_dz: float = 0.06) -> Output:
    ee = ctx.tool("robot.get_ee_pose")["pose"]
    # where the released bowl ends up relative to the hand, in the grasp frame
    # (u: from the jaws toward the bowl centre, v: z x u); calibrated from development episodes
    gx, gy = float(grasp_offset["x"]), float(grasp_offset["y"])
    n = (gx * gx + gy * gy) ** 0.5 or 1.0
    ux, uy = -gx / n, -gy / n
    vx, vy = -uy, ux
    ox = hang_along * ux + hang_lateral * vx
    oy = hang_along * uy + hang_lateral * vy
    x = float(plate_center["x"]) - ox
    y = float(plate_center["y"]) - oy
    z = float(plate_top_z) + pad_clearance + tcp_above_pads
    place = {"position": {"x": x, "y": y, "z": z}, "rotation": ee["rotation"]}
    above = {"position": {"x": x, "y": y, "z": max(z + above_dz, float(ee["position"]["z"]))}, "rotation": ee["rotation"]}
    log.info("place_plan", extra={"data": {"place": place["position"], "above": above["position"]}})
    return {"above_pose": above, "place_pose": place}
