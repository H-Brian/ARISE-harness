"""Find the coloured target square on the white table in the head camera.

The square is visual-only (about 1 mm thick), so depth cannot see it: it is
found by colour against the table. Its colour can be anything from saturated
to a light silver that is barely darker than the soft shadows the seal and the
arms cast, so no single colour threshold separates it. What does separate it
is its shape: an axis-aligned 7 x 7 cm patch (the square is never rotated)
with a sharp edge all round, where a shadow is diffuse and irregular.

1. Every table pixel (depth on the table plane) gets a difference score: its
   colour distance from the table's own colour (median of the table pixels).
2. The score is resampled onto a top-down grid on the square's plane (each
   cell's centre projected into the image through the pixel-centre camera
   model), inside the region the reset can put the square on the seal's side.
3. A 7 x 7 cm box is slid over the grid; the box whose mean score most exceeds
   the mean of a 1 cm ring around it wins (sharp edge, not a shadow).
4. Refinement: cells inside the box grown by `refine_margin_m` whose score is
   above half way between the ring and the box interior form the square; its
   centre is the mid-range of those cells.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    target_center: dict[str, float]
    side: float
    contrast: float
    inside_score: float
    ring_score: float
    size_m: list
    table_rgb: list
    evidence: str


def _frame(observation: dict[str, Any], name: str) -> dict[str, Any]:
    cams = observation.get("cameras") or []
    if isinstance(cams, dict):
        cams = list(cams.values())
    for c in cams:
        if c.get("name") == name:
            return c
    raise ValueError(f"no camera frame named {name!r}")


def _pose_matrix(pose: dict[str, Any]) -> np.ndarray:
    rot, pos = pose["rotation"], pose["position"]
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]]).as_matrix()
    m[:3, 3] = [pos["x"], pos["y"], pos["z"]]
    return m


def _box_sum(ii: np.ndarray, n: int) -> np.ndarray:
    """Sum over every n x n window from an integral image padded with a zero row/col."""
    return ii[n:, n:] - ii[:-n, n:] - ii[n:, :-n] + ii[:-n, :-n]


def run(
    ctx: NodeContext,
    observation: dict[str, Any],
    seal_center: dict[str, float],
    camera_name: str = "head_camera",
    table_z: float = 0.74,
    square_z: float = 0.741,
    square_side_m: float = 0.07,
    table_band_m: float = 0.006,
    cell_m: float = 0.0015,
    ring_m: float = 0.01,
    refine_margin_m: float = 0.006,
    seal_exclude_m: float = 0.035,
    min_contrast: float = 0.04,
) -> Output:
    cam = _frame(observation, camera_name)
    rgb = np.asarray(cam["rgb"], dtype=np.float64)
    depth = np.asarray(cam["depth"], dtype=np.float64)
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    m = _pose_matrix(cam["pose"])
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)  # pixel-centre rays
    rays = np.stack([(us - k[0, 2]) / k[0, 0], (vs - k[1, 2]) / k[1, 1], np.ones_like(depth)], axis=-1)
    valid = np.isfinite(depth) & (depth > 0)
    pts = (rays * depth[..., None]) @ m[:3, :3].T + m[:3, 3]
    on_table = valid & (np.abs(pts[..., 2] - table_z) < table_band_m)

    sx, sy = float(seal_center["x"]), float(seal_center["y"])
    side = 1.0 if sx > 0 else -1.0
    # where the reset can put the square (centre x in [0.05, 0.25] on the seal's side, y in [-0.05, 0.1])
    half = square_side_m / 2
    pad = ring_m + refine_margin_m + 0.01
    x_lo, x_hi = 0.05 - half - pad, 0.25 + half + pad
    y_lo, y_hi = -0.05 - half - pad, 0.10 + half + pad
    gx = np.arange(x_lo, x_hi, cell_m) * side
    gy = np.arange(y_lo, y_hi, cell_m)
    GX, GY = np.meshgrid(gx, gy)                       # rows: y, cols: x (times side)
    world = np.stack([GX, GY, np.full_like(GX, square_z)], axis=-1)
    cam_pts = (world - m[:3, 3]) @ m[:3, :3]           # world -> camera (R^T (p - t))
    u = k[0, 0] * cam_pts[..., 0] / cam_pts[..., 2] + k[0, 2]
    v = k[1, 1] * cam_pts[..., 1] / cam_pts[..., 2] + k[1, 2]
    ui, vi = np.floor(u).astype(int), np.floor(v).astype(int)
    inside_img = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h) & (cam_pts[..., 2] > 0)
    ui, vi = np.clip(ui, 0, w - 1), np.clip(vi, 0, h - 1)
    cell_ok = inside_img & on_table[vi, ui] & (np.hypot(GX - sx, GY - sy) > seal_exclude_m)
    if cell_ok.sum() < 1000:
        raise ValueError(f"target: only {int(cell_ok.sum())} table cells visible in the search region")
    table_rgb = np.median(rgb[on_table & (np.abs(pts[..., 1]) < 0.15)], axis=0)
    diff = np.linalg.norm(rgb - table_rgb, axis=-1) / 255.0
    score = np.where(cell_ok, diff[vi, ui], 0.0)
    okf = cell_ok.astype(np.float64)

    n_in = int(round(square_side_m / cell_m))
    n_out = n_in + 2 * int(round(ring_m / cell_m))
    ii_s = np.pad(score, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    ii_c = np.pad(okf, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    s_in, c_in = _box_sum(ii_s, n_in), _box_sum(ii_c, n_in)
    s_out, c_out = _box_sum(ii_s, n_out), _box_sum(ii_c, n_out)
    r = (n_out - n_in) // 2
    # align: the inner box starting at (i + r, j + r) sits in the outer box starting at (i, j)
    s_in_a = s_in[r:r + s_out.shape[0], r:r + s_out.shape[1]]
    c_in_a = c_in[r:r + s_out.shape[0], r:r + s_out.shape[1]]
    ring_s, ring_c = s_out - s_in_a, c_out - c_in_a
    mean_in = s_in_a / np.maximum(c_in_a, 1.0)
    mean_ring = ring_s / np.maximum(ring_c, 1.0)
    # the square must be mostly visible, and its ring at least partly
    usable = (c_in_a > 0.6 * n_in * n_in) & (ring_c > 0.3 * (n_out * n_out - n_in * n_in))
    contrast = np.where(usable, mean_in - mean_ring, -1.0)
    i, j = np.unravel_index(int(np.argmax(contrast)), contrast.shape)
    best = float(contrast[i, j])
    if best < min_contrast:
        raise ValueError(f"target: no square-shaped patch (best contrast {best:.3f}, table rgb "
                         f"{table_rgb.round(0).tolist()})")
    s_i, s_r = float(mean_in[i, j]), float(mean_ring[i, j])
    # refine inside the winning box grown by the margin
    g = int(round(refine_margin_m / cell_m))
    r0, r1 = max(i + r - g, 0), min(i + r + n_in + g, score.shape[0])
    c0, c1 = max(j + r - g, 0), min(j + r + n_in + g, score.shape[1])
    sub = score[r0:r1, c0:c1]
    sub_ok = cell_ok[r0:r1, c0:c1]
    sel = sub_ok & (sub > 0.5 * (s_i + s_r))
    if sel.sum() < 0.4 * n_in * n_in:
        raise ValueError(f"target: refined square has only {int(sel.sum())} cells")
    xs, ys = GX[r0:r1, c0:c1][sel], GY[r0:r1, c0:c1][sel]
    x_a, x_b = np.percentile(xs, [0.5, 99.5])
    y_a, y_b = np.percentile(ys, [0.5, 99.5])
    cx, cy = 0.5 * (x_a + x_b), 0.5 * (y_a + y_b)
    # a side hidden (e.g. behind the seal) shortens the extent; trust the box centre on that axis
    box_cx = float(GX[0, j + r + n_in // 2])
    box_cy = float(GY[i + r + n_in // 2, 0])
    size = [float(x_b - x_a), float(y_b - y_a)]
    if abs(size[0] - square_side_m) > 0.012:
        cx = box_cx
    if abs(size[1] - square_side_m) > 0.012:
        cy = box_cy
    out: Output = {
        "target_center": {"x": float(cx), "y": float(cy), "z": float(square_z)},
        "side": side, "contrast": best, "inside_score": s_i, "ring_score": s_r, "size_m": size,
        "table_rgb": table_rgb.tolist(),
        "evidence": f"square {size[0]*100:.1f} x {size[1]*100:.1f} cm at ({cx:.4f}, {cy:.4f}); "
                    f"box ({box_cx:.4f}, {box_cy:.4f}); score in {s_i:.3f} ring {s_r:.3f}",
    }
    log.info("target", extra={"data": {"center": [cx, cy], "box": [box_cx, box_cy], "size": size,
                                        "in": s_i, "ring": s_r}})
    return out
