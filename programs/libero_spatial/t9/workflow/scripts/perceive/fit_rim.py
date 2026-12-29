"""Fit the circular rim of a round object (bowl, plate) from its depth cloud.

Takes the cloud perceive_by_height returned for the blob, keeps the top band of
points (the rim, seen from the fixed scene camera) and fits a circle to their
XY by least squares. The rim centre is a better grasp/placement reference than
the OBB centre, because one camera sees the far wall and the near wall of a
round object unequally and percentile extents shift with that.
"""
import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    center: dict
    top_z: float
    radius: float
    n_ring: int
    residual_mm: float
    method: str


def _circle(xy: np.ndarray) -> tuple[np.ndarray, float, float]:
    a = np.column_stack([2 * xy[:, 0], 2 * xy[:, 1], np.ones(len(xy))])
    b = (xy ** 2).sum(axis=1)
    sol, *_ = np.linalg.lstsq(a, b, rcond=None)
    c = sol[:2]
    r = float(np.sqrt(max(sol[2] + c @ c, 0.0)))
    res = np.abs(np.linalg.norm(xy - c, axis=1) - r)
    return c, r, float(np.median(res))


def run(ctx: NodeContext, cloud: Any, obb: Any = None, ring_band_m: float = 0.012,
        r_min: float = 0.02, r_max: float = 0.09, label: str = "object") -> Output:
    pts = np.asarray((cloud or {}).get("points", []), dtype=np.float64).reshape(-1, 3)
    if len(pts) < 20:
        raise RuntimeError(f"{label}: only {len(pts)} cloud points, cannot fit rim")
    top = float(np.percentile(pts[:, 2], 98))
    ring = pts[pts[:, 2] >= top - ring_band_m]
    method = "circle"
    c = None
    r = 0.0
    resid = 0.0
    if len(ring) >= 20:
        c, r, resid = _circle(ring[:, :2])
        # one robust refit without the worst points
        d = np.abs(np.linalg.norm(ring[:, :2] - c, axis=1) - r)
        keep = d <= max(3 * resid, 0.004)
        if keep.sum() >= 20:
            c, r, resid = _circle(ring[keep, :2])
    if c is None or not (r_min <= r <= r_max):
        method = "obb"
        oc = (obb or {}).get("center")
        if not oc:
            raise RuntimeError(f"{label}: rim fit failed (r={r:.3f}) and no obb centre")
        c = np.array([oc["x"], oc["y"]])
    out = {"center": {"x": float(c[0]), "y": float(c[1]), "z": top}, "top_z": top, "radius": float(r),
           "n_ring": int(len(ring)), "residual_mm": resid * 1000.0, "method": method}
    log.info(f"{label}_rim", extra={"data": out})
    return out
