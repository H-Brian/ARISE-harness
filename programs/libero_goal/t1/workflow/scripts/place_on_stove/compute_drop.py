"""Drop pose that puts the held bowl's centre over the burner plate centre
(transporting-objects compute_drop_pose, specialised for a rim grasp: the
held object's centre is offset from the tool centre by the grasp offset, so
this is the drop_offset correction folded in)."""
from typing import Any, TypedDict
import logging

from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    approach_pose: dict
    drop_pose: dict
    retreat_pose: dict


def _pose(x, y, z, rot) -> dict:
    return {"position": {"x": float(x), "y": float(y), "z": float(z)}, "rotation": dict(rot)}


def run(ctx: NodeContext, stove_center: dict, stove_top_z: float, table_z: float, grasp_pose: dict,
        grasp_offset_xy: dict, clearance_m: float = 0.012, approach_above_m: float = 0.05,
        retreat_m: float = 0.08) -> Output:
    rot = grasp_pose["rotation"]
    x = stove_center["x"] - grasp_offset_xy["x"]
    y = stove_center["y"] - grasp_offset_xy["y"]
    z = grasp_pose["position"]["z"] + (stove_top_z - table_z) + clearance_m
    log.info("drop", extra={"data": {"drop": [x, y, z]}})
    return {"approach_pose": _pose(x, y, z + approach_above_m, rot),
            "drop_pose": _pose(x, y, z, rot),
            "retreat_pose": _pose(x, y, z + retreat_m, rot)}
