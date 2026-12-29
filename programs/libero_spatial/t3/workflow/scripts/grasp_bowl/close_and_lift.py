"""Close on the rim, lift, and check by vision that the bowl left the cookie box.

The jaw reading is not usable here: the bowl wall is ~3 mm thick, so a good rim grasp and an
empty close both read a fraction near 0. Instead the agentview depth is read where the bowl
stood: before the lift ~2000 pixels stand 3.5-9 cm above the table there; after a successful
lift the bowl hangs 10+ cm higher and the patch shows only the cookie box.
"""
import logging
from typing import Any, TypedDict

import numpy as np
from scipy.spatial.transform import Rotation

from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    exit: str
    residual_px: int
    gripper_fraction: float
    observation: Any


def _world(cam: dict) -> tuple[np.ndarray, np.ndarray]:
    depth = np.asarray(cam["depth"], dtype=np.float64)
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0)
    z = np.where(valid, depth, 0.0)
    pc = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], axis=-1)
    r, p = cam["pose"]["rotation"], cam["pose"]["position"]
    R = Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix()
    return pc @ R.T + np.array([p["x"], p["y"], p["z"]]), valid


def run(ctx: NodeContext, bowl_center: dict, surface_z: float, lift_z: float = 0.25,
        close_steps: int = 12, roi_radius: float = 0.06, band: list | None = None,
        max_residual_px: int = 300) -> Output:
    band = band or [0.035, 0.09]
    ctx.tool("robot.close_gripper", settle_steps=close_steps)
    ee = ctx.tool("robot.get_ee_pose")["pose"]
    up = {"position": {"x": ee["position"]["x"], "y": ee["position"]["y"], "z": lift_z},
          "rotation": ee["rotation"]}
    ctx.tool("robot.go_to_pose", pose=up, tolerance=0.01, max_steps=40)
    obs = ctx.tool("robot.get_observation")
    cam = next(c for c in obs["cameras"] if c["name"] == "agentview")
    W, valid = _world(cam)
    dxy = np.hypot(W[..., 0] - bowl_center["x"], W[..., 1] - bowl_center["y"])
    hgt = W[..., 2] - surface_z
    n = int((valid & (dxy < roi_radius) & (hgt > band[0]) & (hgt < band[1])).sum())
    frac = float(obs["arms"][0]["gripper_fraction"])
    ok = n <= max_residual_px
    log.info("lift_check", extra={"data": {"residual_px": n, "fraction": frac, "ok": ok}})
    return {"exit": "grasped" if ok else "missed", "residual_px": n, "gripper_fraction": frac,
            "observation": obs}
