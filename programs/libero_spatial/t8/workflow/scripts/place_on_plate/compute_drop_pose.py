"""Drop pose over the plate for a rim-held bowl (adapted transporting-objects compute_drop).

The bowl hangs off the TCP by the grasp offset, so the TCP goes to
plate_centre + offset; the height keeps the grasp-time TCP-to-bowl-base
relation and lowers the bowl base to ``drop_gap`` above the plate surface.
"""
import logging
from typing import TypedDict

from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    lift_pose: dict
    above_pose: dict
    place_pose: dict
    retreat_pose: dict


def run(ctx: NodeContext, plate_obb: dict, grasp_offset: dict, grasp_z: float, table_z: float,
        ee_pose_at_grasp: dict | None = None,
        plate_surface: float = 0.006, drop_gap: float = 0.012, carry_dz: float = 0.07) -> Output:
    ee = ctx.tool("robot.get_ee_pose")["pose"]
    # carry with the planned top-down grasp rotation: the live reading after a
    # far-reach grasp carries the servo's tilt, and re-commanding it stalls
    rot = (ee_pose_at_grasp or ee)["rotation"]
    px = float(plate_obb["center"]["x"]) + float(grasp_offset["x"])
    py = float(plate_obb["center"]["y"]) + float(grasp_offset["y"])
    zp = float(grasp_z) + plate_surface + drop_gap
    carry = zp + carry_dz
    p = ee["position"]
    out = {
        "lift_pose": {"position": {"x": float(p["x"]), "y": float(p["y"]), "z": carry}, "rotation": rot},
        "above_pose": {"position": {"x": px, "y": py, "z": carry}, "rotation": rot},
        "place_pose": {"position": {"x": px, "y": py, "z": zp}, "rotation": rot},
        "retreat_pose": {"position": {"x": px, "y": py, "z": zp + 0.06}, "rotation": rot},
    }
    log.info("place", extra={"data": {k: v["position"] for k, v in out.items()}})
    return out
