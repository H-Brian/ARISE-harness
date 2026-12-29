"""Perceive the plate, the cream-cheese box and the stove from one RGB-D frame.

Adapted from perceiving-objects-by-height: every depth pixel gets its height
above a fitted table plane; objects are connected blobs inside a height band,
told apart by footprint size and height (no text prompt, no VLM).

- plate: flat disc (top <= 25 mm, footprint ~0.14 m)
- cheese box: flat box lying down (~0.08 x 0.04 m footprint, ~19 mm tall)
- stove: square slab ~0.19 m, top 15..45 mm (front edge = +x edge)

The push target (front of the stove) is placed relative to the perceived
stove: in front of its front edge, centred on its y.
All coordinates are the connector (robot-base) frame.
"""
from typing import Any, TypedDict
import logging
import numpy as np
from gap import NodeContext
from scipy.ndimage import binary_closing, binary_dilation, binary_opening, label
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    plate_center: list
    plate_radius: float
    cheese_found: bool
    cheese_center: list
    cheese_extent: list
    bowl_found: bool
    bowl_center: list
    stove_center: list
    stove_front_x: float
    target_xy: list
    table_z: float
    evidence: str


def _frame(cameras: Any, name: str) -> dict | None:
    if isinstance(cameras, dict):
        cameras = list(cameras.values())
    return next((c for c in cameras or [] if c.get("name") == name), None)


def _pose_matrix(pose: dict) -> np.ndarray:
    rot, pos = pose["rotation"], pose["position"]
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]]).as_matrix()
    m[:3, 3] = [pos["x"], pos["y"], pos["z"]]
    return m


def _world_points(cam: dict) -> tuple[np.ndarray, np.ndarray]:
    depth = np.asarray(cam["depth"], dtype=np.float64)
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0.05) & (depth < 3.0)
    z = np.where(valid, depth, 0.0)
    pc = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], axis=-1)
    m = _pose_matrix(cam["pose"])
    return pc @ m[:3, :3].T + m[:3, 3], valid


def _table_z(world: np.ndarray, valid: np.ndarray) -> float:
    zs = world[valid][:, 2]
    zs = zs[(zs > -0.2) & (zs < 0.2)]
    hist, edges = np.histogram(zs, bins=400, range=(-0.2, 0.2))
    i = int(np.argmax(hist))
    near = zs[np.abs(zs - 0.5 * (edges[i] + edges[i + 1])) < 0.004]
    return float(np.median(near))


def _blobs(mask: np.ndarray, min_px: int) -> list[np.ndarray]:
    lab, n = label(mask, structure=np.ones((3, 3), dtype=bool))
    out = []
    for i in range(1, n + 1):
        m = lab == i
        if int(m.sum()) >= min_px:
            out.append(m)
    return out


def _extent(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.percentile(p[:, :2], 1, axis=0), np.percentile(p[:, :2], 99, axis=0)


def run(ctx: NodeContext, cameras: Any = None, camera_name: str = "agentview",
        target_offset_x: float = 0.125, target_offset_y: float = 0.0,
        min_x_m: float = 0.2) -> Output:
    cam = _frame(cameras, camera_name)
    if cam is None:
        raise RuntimeError(f"no camera frame {camera_name!r}")
    world, valid = _world_points(cam)
    tz = _table_z(world, valid)
    hgt = np.where(valid, world[..., 2] - tz, np.nan)

    # work volume: the table in front of the arm (exclude the arm's own column/pedestal)
    work = valid & (world[..., 0] > min_x_m)
    # ---- flat blobs (4..25 mm): plate (~0.13 m disc) and the cheese box (~0.08 x 0.04 m, ~19 mm tall)
    flat = binary_opening(work & (hgt > 0.004) & (hgt < 0.025), iterations=2)
    plate, cheese, cands = None, None, []
    for m in _blobs(flat, 150):
        p = world[m]
        lo, hi = _extent(p)
        size = hi - lo
        top = float(np.percentile(hgt[m], 98))
        ring = binary_dilation(m, iterations=4) & ~m & valid
        taller = float(np.mean(hgt[ring] > 0.03)) if ring.any() else 0.0
        cands.append([round(float(v), 3) for v in [*(0.5 * (lo + hi)), *size, top, taller]])
        if taller > 0.15:   # the low part of a taller object (bowl base, bottle), not a flat object
            continue
        if 0.10 < size[0] < 0.19 and 0.10 < size[1] < 0.19:
            if plate is None or m.sum() > plate[0].sum():
                plate = (m, lo, hi)
        elif 0.05 < max(size) < 0.11 and 0.025 < min(size) < 0.065 and 0.010 < top < 0.03:
            if cheese is None or m.sum() > cheese[0].sum():
                cheese = (m, lo, hi)
    if plate is None:
        raise RuntimeError(f"plate not found; flat blobs (cx,cy,sx,sy,top)={cands}")
    _, lo, hi = plate
    r_y = 0.5 * (hi[1] - lo[1])
    plate_c = np.array([hi[0] - r_y, 0.5 * (lo[1] + hi[1])])  # near (+x) edge fully visible

    # ---- bowl: round blob 0.08..0.13 wide standing 35..70 mm (an obstacle beside the plate)
    band = work & (hgt > 0.025) & (hgt < 0.09)
    # drop the lower part of taller things standing next to the bowl (the wine bottle): any band pixel
    # within 2.5 cm (horizontally) of a point higher than 7 cm
    high = world[work & (hgt > 0.07) & (hgt < 0.4)][:, :2]
    if len(high):
        from scipy.spatial import cKDTree
        idx = np.flatnonzero(band.ravel())
        dist, _ = cKDTree(high[::3]).query(world.reshape(-1, 3)[idx, :2], k=1)
        flat_band = band.ravel().copy()
        flat_band[idx[dist < 0.025]] = False
        band = flat_band.reshape(band.shape)
    # the bowl seen from above is a ring (its floor is below the band); close it back into one blob
    tall = binary_closing(binary_opening(band, iterations=1), iterations=6)
    bowl = None
    for mm in _blobs(tall, 150):
        p = world[mm]
        lo4, hi4 = _extent(p)
        size = hi4 - lo4
        top = float(np.percentile(hgt[mm], 98))
        if 0.07 < size[0] < 0.14 and 0.07 < size[1] < 0.14 and 0.035 < top < 0.075:
            if bowl is None or mm.sum() > bowl[0].sum():
                bowl = (mm, lo4, hi4)

    # ---- stove: square slab 0.15..0.30, top 15..45 mm; front edge = its +x edge
    slab = binary_opening(work & (hgt > 0.015) & (hgt < 0.045), iterations=2)
    stove = None
    for mm in _blobs(slab, 400):
        p = world[mm]
        lo3, hi3 = _extent(p)
        size = hi3 - lo3
        if 0.13 < size[0] < 0.32 and 0.15 < size[1] < 0.26:
            if stove is None or mm.sum() > stove[0].sum():
                stove = (mm, lo3, hi3)
    if stove is None:
        raise RuntimeError(f"stove not found (table z {tz:.3f})")
    _, lo3, hi3 = stove
    stove_c = 0.5 * (lo3 + hi3)
    front_x = float(hi3[0])
    target = [front_x + target_offset_x, float(stove_c[1]) + target_offset_y]

    out: Output = {
        "route": "found",
        "plate_center": [float(plate_c[0]), float(plate_c[1])],
        "plate_radius": float(r_y),
        "cheese_found": cheese is not None,
        "cheese_center": [float(0.5 * (cheese[1][0] + cheese[2][0])), float(0.5 * (cheese[1][1] + cheese[2][1]))] if cheese else [0.0, 0.0],
        "cheese_extent": [float(cheese[1][0]), float(cheese[1][1]), float(cheese[2][0]), float(cheese[2][1])] if cheese else [0, 0, 0, 0],
        "bowl_found": bowl is not None,
        "bowl_center": [float(0.5 * (bowl[1][0] + bowl[2][0])), float(0.5 * (bowl[1][1] + bowl[2][1]))] if bowl else [0.0, 0.0],
        "stove_center": [float(stove_c[0]), float(stove_c[1])],
        "stove_front_x": front_x,
        "target_xy": target,
        "table_z": tz,
        "evidence": f"plate r={r_y:.3f}; flat blobs={cands}",
    }
    log.info("perceived", extra={"data": {k: v for k, v in out.items() if k != "evidence"}})
    return out
