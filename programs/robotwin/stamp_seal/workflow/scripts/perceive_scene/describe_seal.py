"""Seal axis and height from the by-height blob's cloud, plus the arm to use.

The head camera looks down on the seal from the front, so the blob also holds
the near face and, off-centre, one side face: its footprint is biased toward
the camera. The top face is seen whole, so the axis is the mid-range of the
points within `top_band_m` of the top (1-99 %). Height is the blob's 98 % top.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    seal_center: dict[str, float]
    seal_height_m: float
    seal_top_size_m: list
    arm_id: int


def run(ctx: NodeContext, cloud: dict[str, Any], height_m: float, table_z: float = 0.74,
        top_band_m: float = 0.004) -> Output:
    pts = np.asarray(cloud["points"], dtype=np.float64).reshape(-1, 3)
    if len(pts) < 30:
        raise ValueError(f"seal: only {len(pts)} points")
    if not (0.03 < height_m < 0.15):
        raise ValueError(f"seal: implausible height {height_m:.3f} m")
    top = table_z + height_m
    t = pts[pts[:, 2] > top - top_band_m]
    if len(t) < 10:
        raise ValueError(f"seal: only {len(t)} top-face points")
    lo, hi = np.percentile(t[:, :2], 1, axis=0), np.percentile(t[:, :2], 99, axis=0)
    c = (lo + hi) / 2
    arm_id = 1 if float(c[0]) > 0 else 0
    out: Output = {"seal_center": {"x": float(c[0]), "y": float(c[1]), "z": float(table_z)},
                   "seal_height_m": float(height_m), "seal_top_size_m": (hi - lo).tolist(),
                   "arm_id": arm_id}
    log.info("seal", extra={"data": {**out, "n_top": int(len(t))}})
    return out
