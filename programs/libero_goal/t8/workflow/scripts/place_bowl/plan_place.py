"""Place pose: carry the bowl so its perceived centre lands over the plate's perceived
centre, keeping the grasp offset (TCP relative to bowl centre) and the grasp orientation;
release height puts the bowl base `release_gap_m` above the plate floor."""
from typing import Any
from gap import NodeContext
from typing import TypedDict as _TD


class Output(_TD, total=False):
    pass



def run(ctx: NodeContext, plate_center: Any = None, plate_floor_z: float = -0.004,
        grasp_offset: Any = None, grasp_pose: Any = None, table_z: float = -0.011,
        release_gap_m: float = 0.012, carry_z: float = 0.075) -> Output:
    ee = ctx.tool("robot.get_ee_pose")["pose"]
    rot = ee["rotation"]
    # bowl base sits ~table_z when grasped; TCP height above bowl base = grasp_offset.z
    tx = plate_center["x"] + grasp_offset["x"]
    ty = plate_center["y"] + grasp_offset["y"]
    tz = plate_floor_z + release_gap_m + grasp_offset["z"]
    return {"place_pose": {"position": {"x": tx, "y": ty, "z": tz}, "rotation": rot},
            "above_pose": {"position": {"x": tx, "y": ty, "z": max(carry_z, tz + 0.03)}, "rotation": rot}}
