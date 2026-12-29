"""Recovery after an empty close: open the jaws and rise back to the hover height
so the approach can be retried from a clean state."""
from typing import TypedDict
from gap import NodeContext


class Output(TypedDict):
    status: str


def run(ctx: NodeContext, rotation: dict, grasp_xy: dict, bowl_rim_z: float,
        hover_dz: float = 0.05, pad_offset: float = 0.107) -> Output:
    ctx.tool("robot.open_gripper", settle_steps=6)
    try:
        ctx.tool("robot.go_to_pose_cartesian", pose={"position": {"x": grasp_xy["x"], "y": grasp_xy["y"],
                                                                 "z": bowl_rim_z + hover_dz + pad_offset}, "rotation": rotation})
    except Exception:
        pass
    return {"status": "retry"}
