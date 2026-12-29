"""Locate the stove's control knob from the fixed agentview RGB-D camera.

Adapted from perceiving-objects-by-height: every valid depth pixel gets its
height above the fitted table plane; the knob is the dark (black plastic)
blob standing 3.5-12 cm above the table inside a broad search region on the
robot's left (the stove side). Returns the knob's axis (centre of the dark
disc + fin), the top of the fin and the fin's long-axis heading.
"""
from typing import Any, TypedDict
import logging
import numpy as np
from gap import NodeContext
from scipy.ndimage import label
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    knob_center: dict
    fin_top_z: float
    table_z: float
    fin_yaw_deg: float
    n_points: int
    evidence: str


def _frame(cameras: Any, name: str) -> dict | None:
    lst = cameras if isinstance(cameras, list) else list((cameras or {}).values())
    return next((c for c in lst if c.get("name") == name), None)


def _world(frame: dict) -> tuple[np.ndarray, np.ndarray]:
    depth = np.asarray(frame["depth"], dtype=np.float64)
    k = np.asarray(frame["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0)
    z = np.where(valid, depth, 0.0)
    cam = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], axis=-1)
    p = frame["pose"]
    r = Rotation.from_quat([p["rotation"][a] for a in "xyzw"]).as_matrix()
    t = np.array([p["position"][a] for a in "xyz"])
    return cam @ r.T + t, valid


def run(
    ctx: NodeContext,
    cameras: Any = None,
    camera_name: str = "agentview",
    roi_min: Any = (0.10, 0.05),
    roi_max: Any = (0.42, 0.40),
    near: Any = None,
    near_radius_m: float = 0.07,
    table_z_known: Any = None,
    dark_max: int = 50,
    min_height_m: float = 0.035,
    max_height_m: float = 0.12,
    min_points: int = 40,
) -> Output:
    cam = _frame(cameras, camera_name)
    if cam is None:
        raise RuntimeError(f"no camera frame named {camera_name!r}")
    world, valid = _world(cam)
    z = world[..., 2]
    if table_z_known is not None:
        table_z = float(table_z_known)
    else:
        zs = z[valid & (np.abs(z) < 0.3)]
        hist, edges = np.histogram(zs, bins=300, range=(-0.3, 0.3))
        i = int(np.argmax(hist))
        table_z = float(np.median(zs[(zs >= edges[i] - 0.004) & (zs <= edges[i + 1] + 0.004)]))
    height = z - table_z
    rgb = np.asarray(cam["rgb"]).astype(np.int32)
    roi = ((world[..., 0] > roi_min[0]) & (world[..., 0] < roi_max[0])
           & (world[..., 1] > roi_min[1]) & (world[..., 1] < roi_max[1]))
    if near is not None:
        roi &= np.hypot(world[..., 0] - float(near["x"]), world[..., 1] - float(near["y"])) < near_radius_m
    mask = valid & roi & (rgb.max(-1) < dark_max) & (height > min_height_m) & (height < max_height_m)
    labels, n = label(mask, structure=np.ones((3, 3), bool))
    best, best_n = None, 0
    for lab in range(1, n + 1):
        m = labels == lab
        c = int(m.sum())
        if c > best_n:
            best, best_n = m, c
    if best is None or best_n < min_points:
        raise RuntimeError(f"knob not found: largest dark blob {best_n} px above {min_height_m} m in ROI")
    pts = world[best]
    xy = pts[:, :2]
    ctr = xy.mean(0)
    cov = np.cov((xy - ctr).T)
    evals, evecs = np.linalg.eigh(cov)
    ax = evecs[:, -1]
    yaw = float(np.degrees(np.arctan2(ax[1], ax[0])))
    top = float(np.percentile(pts[:, 2], 98))
    out = {
        "route": "found",
        "knob_center": {"x": float(ctr[0]), "y": float(ctr[1]), "z": float(table_z)},
        "fin_top_z": top,
        "table_z": table_z,
        "fin_yaw_deg": yaw,
        "n_points": best_n,
        "evidence": f"dark blob {best_n} px, centre ({ctr[0]:.3f},{ctr[1]:.3f}), top {top - table_z:.3f} m above table, "
                    f"extent x[{pts[:,0].min():.3f},{pts[:,0].max():.3f}] y[{pts[:,1].min():.3f},{pts[:,1].max():.3f}]",
    }
    log.info("knob", extra={"data": {k: v for k, v in out.items()}})
    return out
