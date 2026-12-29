"""Choose a free patch of table to park the bowl while the drawer is opened, from the scene camera's depth.

The open drawer will overhang the bowl's current place, so the bowl is
moved a short way toward the robot first. Candidate spots on a grid are
scored by their clearance to every depth point standing on the table (the
other objects; the bowl itself excluded) - with a larger margin to tall
objects such as the bottle, which a bowl lifted by one side of its rim
(and so tilting) could catch on; the nearest spot with enough clearance that also keeps the later rim grasp clear of the drawer's swept
volume (x below `max_x`) is chosen."""
from typing import Any, TypedDict
import logging
import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    spot: dict
    clearance_m: float


def _world(cam):
    depth = np.asarray(cam["depth"], dtype=np.float64)
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0)
    z = np.where(valid, depth, 0.0)
    pc = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], -1)
    r, p = cam["pose"]["rotation"], cam["pose"]["position"]
    R = Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix()
    return (pc @ R.T + np.array([p["x"], p["y"], p["z"]]))[valid]


def run(ctx: NodeContext, bowl_center: dict, table_z: float, radius: float, min_clear_m: float = 0.068,
        tall_clear_m: float = 0.09, tall_m: float = 0.05,
        max_x: float = 0.525, x_range: Any = (0.40, 0.56), y_range: Any = (-0.04, 0.12),
        camera_name: str = "agentview") -> Output:
    obs = ctx.tool("robot.get_observation")
    cams = obs.get("cameras") or []
    if isinstance(cams, dict):
        cams = list(cams.values())
    cam = next((c for c in cams if c.get("name") == camera_name), None)
    P = _world(cam)
    bx, by = float(bowl_center["x"]), float(bowl_center["y"])
    tz = float(table_z)
    occ = P[(P[:, 2] > tz + 0.006) & (P[:, 2] < tz + 0.18)]
    occ = occ[np.hypot(occ[:, 0] - bx, occ[:, 1] - by) > float(radius) + 0.012]
    best = None
    for min_clear in (float(min_clear_m), float(min_clear_m) - 0.006):   # relax a little if nothing fits
        for x in np.arange(x_range[0], x_range[1] + 1e-9, 0.01):
            for y in np.arange(y_range[0], y_range[1] + 1e-9, 0.01):
                if x > max_x:
                    continue
                near = occ[(np.abs(occ[:, 0] - x) < 0.15) & (np.abs(occ[:, 1] - y) < 0.15)]
                dist = np.hypot(near[:, 0] - x, near[:, 1] - y)
                clr = float(dist.min()) if len(near) else 0.15
                tall = near[:, 2] > tz + tall_m
                clr_tall = float(dist[tall].min()) if tall.any() else 0.15
                # a bowl lifted by one side of its rim tilts; keep it well away from tall things (a bottle)
                if clr < min_clear:
                    continue
                d = float(np.hypot(x - bx, y - by))
                # short moves keep the episode inside its step budget; room from tall objects is traded
                # against distance (each missing millimetre of it costs 1.5 mm of extra move)
                key = (d + 1.5 * max(0.0, tall_clear_m - clr_tall), -clr)
                if best is None or key < best[0]:
                    best = (key, x, y, clr)

        if best is not None:
            break
    if best is None:
        raise RuntimeError("no free table patch to park the bowl")
    _, x, y, clr = best
    log.info("staging_spot", extra={"data": {"spot": [x, y], "clearance": clr, "cost": best[0][0]}})
    return {"spot": {"x": float(x), "y": float(y), "z": tz}, "clearance_m": clr}
