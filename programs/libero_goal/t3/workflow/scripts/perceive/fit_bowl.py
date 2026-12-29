"""Fit the bowl's rim circle to the height-blob cloud (top-down wrist view).

The rim is the highest ring of the blob; an algebraic circle fit to those
points gives the bowl axis far more precisely than the centroid of the
visible surface (which leans toward the camera)."""
from typing import Any, TypedDict
import logging
import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    bowl_center: dict
    rim_z: float
    radius: float
    table_z: float
    evidence: str


def run(ctx: NodeContext, cloud: dict, obb: dict, min_radius: float = 0.035, max_radius: float = 0.07) -> Output:
    pts = np.asarray((cloud or {}).get("points", np.zeros((0, 3))), dtype=np.float64).reshape(-1, 3)
    bad = {"route": "not_found", "bowl_center": {"x": 0.0, "y": 0.0, "z": 0.0}, "rim_z": 0.0, "radius": 0.0,
           "table_z": 0.0, "evidence": ""}
    if len(pts) < 100:
        raise RuntimeError(f"bowl rim fit: only {len(pts)} points")
    ztop = np.percentile(pts[:, 2], 99.5)
    rim = pts[pts[:, 2] > ztop - 0.006]
    A = np.c_[2 * rim[:, 0], 2 * rim[:, 1], np.ones(len(rim))]
    b = (rim[:, :2] ** 2).sum(1)
    c = np.linalg.lstsq(A, b, rcond=None)[0]
    r = float(np.sqrt(max(c[2] + c[0] ** 2 + c[1] ** 2, 0.0)))
    table_z = float(obb["center"]["z"] - obb["extent"]["z"]) if obb else float(np.min(pts[:, 2]))
    ev = f"rim circle centre ({c[0]:.4f}, {c[1]:.4f}) r {r:.4f}, rim z {np.median(rim[:, 2]):.4f}, table {table_z:.4f}"
    log.info("bowl", extra={"data": {"evidence": ev}})
    if not (min_radius < r < max_radius):
        raise RuntimeError("bowl rim fit: implausible radius: " + ev)
    return {"route": "found", "bowl_center": {"x": float(c[0]), "y": float(c[1]), "z": float(np.median(rim[:, 2]))},
            "rim_z": float(np.median(rim[:, 2])), "radius": r, "table_z": table_z, "evidence": ev}
