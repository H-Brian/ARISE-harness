"""Did the bottle leave the table? Look with the fixed head camera after the lift.

A held bottle hangs at least the lift height above the table, so every pixel of
it sits higher than ``low_band_m``; a bottle still standing (or lying) on the
table shows a patch of pixels between 1.2 cm and ``low_band_m`` near where it
stood. Names the subgraph exit, ``grasped`` or ``missed``; on a miss the jaws are opened again so the
next attempt can approach, and the arm goes home so the head camera's next look
at the table is not blocked by it.
"""

import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)


class Output(TypedDict):
    exit: str  # "grasped" | "missed"
    low_pixels: int


def _world(cam: dict) -> tuple[np.ndarray, np.ndarray]:
    depth = np.asarray(cam["depth"], dtype=np.float64)
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0)
    z = np.where(valid, depth, 0.0)
    pc = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], axis=-1)
    if cam.get("pose_mat") is not None:
        m = np.asarray(cam["pose_mat"], dtype=np.float64)
    else:
        p, r = cam["pose"]["position"], cam["pose"]["rotation"]
        m = np.eye(4)
        m[:3, :3] = Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix()
        m[:3, 3] = [p["x"], p["y"], p["z"]]
    return pc @ m[:3, :3].T + m[:3, 3], valid


def run(ctx: NodeContext, bottle_obb: dict, arm_id: int, camera_name: str = "head_camera", low_band_m: float = 0.05,
        radius_m: float = 0.15, min_pixels: int = 40) -> Output:
    obs = ctx.tool("robot.get_observation")
    cams = obs["cameras"] if isinstance(obs["cameras"], list) else list(obs["cameras"].values())
    cam = next(c for c in cams if c.get("name") == camera_name)
    world, valid = _world(cam)
    c = bottle_obb["center"]
    table = float(c["z"]) - float(bottle_obb["extent"]["z"])
    hgt = world[..., 2] - table
    near = np.hypot(world[..., 0] - c["x"], world[..., 1] - c["y"]) < radius_m
    low = valid & near & (hgt > 0.012) & (hgt < low_band_m)
    n = int(low.sum())
    route = "missed" if n >= min_pixels else "grasped"
    if route == "missed":
        # open, and take the arm out of the head camera's view of the table before anyone looks again
        ctx.tool("robot.open_gripper", arm_id=int(arm_id))
        try:
            ctx.tool("robot.go_home", arm_id=int(arm_id))
        except Exception as exc:  # a refused plan raises and nothing moves
            logger.info(f"go_home refused: {exc}")
    logger.info(f"check_lifted: {n} px between 1.2 and {low_band_m * 100:.0f} cm near the start -> {route}")
    return {"exit": route, "low_pixels": n}
