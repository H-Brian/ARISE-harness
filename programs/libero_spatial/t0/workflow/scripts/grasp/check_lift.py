"""After the lift, look whether the bowl came up: a bowl rim still standing where the
target was (within 6 cm, at the target's own rim height) means the grasp missed."""
import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    n_left: int


def run(ctx: NodeContext, observation: dict[str, Any], target_xy: dict, table_z: float, target_rim_h: float = 0.051,
        camera_name: str = "agentview", max_left_px: int = 150) -> Output:
    cam = next(c for c in observation["cameras"] if c.get("name") == camera_name)
    dep = np.asarray(cam["depth"], dtype=np.float64)
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    hh, w = dep.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(hh))
    c = np.stack([(us - k[0, 2]) * dep / k[0, 0], (vs - k[1, 2]) * dep / k[1, 1], dep], -1)
    p = cam["pose"]
    W = c @ Rotation.from_quat([p["rotation"][a] for a in "xyzw"]).as_matrix().T + np.array([p["position"][a] for a in "xyz"])
    h = W[..., 2] - float(table_z)
    t = np.array([target_xy["x"], target_xy["y"]])
    r = np.linalg.norm(W[..., :2] - t, axis=-1)
    band = (h > float(target_rim_h) - 0.012) & (h < float(target_rim_h) + 0.015)  # the target's own rim, not what it sat on
    left = int((np.isfinite(h) & band & (r < 0.06)).sum())
    route = "lifted" if left <= max_left_px else "missed"
    log.info("lift_check", extra={"data": {"route": route, "n_left": left}})
    return {"route": route, "n_left": left}
