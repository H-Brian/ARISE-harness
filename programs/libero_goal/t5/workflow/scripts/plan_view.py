"""Hand pose that puts the wrist camera straight above the goal (pointing-wrist-cameras, top-down case).

The camera mount (TCP -> camera offset) is read from the current observation of
the same arm, not assumed; orientation is kept (camera already looks down).
"""
from typing import Any, TypedDict
from gap import NodeContext


class Output(TypedDict):
    view_pose: dict
    cam_offset: list


def _frame(cameras, name):
    if isinstance(cameras, dict):
        cameras = list(cameras.values())
    return next((c for c in cameras or [] if c.get("name") == name), None)


def run(ctx: NodeContext, cameras: Any = None, arms: Any = None, target_xy: Any = None,
        table_z: float = -0.012, camera_height_m: float = 0.30,
        camera_name: str = "robot0_eye_in_hand") -> Output:
    ee = arms[0]["ee_pose"]
    cam = _frame(cameras, camera_name)
    cp, ep = cam["pose"]["position"], ee["position"]
    off = [cp["x"] - ep["x"], cp["y"] - ep["y"], cp["z"] - ep["z"]]
    pose = {"position": {"x": float(target_xy[0] - off[0]), "y": float(target_xy[1] - off[1]),
                         "z": float(table_z + camera_height_m - off[2])},
            "rotation": dict(ee["rotation"])}
    return {"view_pose": pose, "cam_offset": off}
