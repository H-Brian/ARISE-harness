"""Pad centre from its seen footprint and its known size (7 x 13 cm, long side along world y).

The pad is a 1-2 mm thin box lying axis-aligned on the table, so the head
camera's height band finds it (perceive_by_height), but parts of it can be
out of view: its near end falls below the image's bottom edge, its outer
side past the image's side edge or behind the arm parked on that side, and
the mouse can hide part of its near end. A cut edge makes the measured extent
short. Then the centre is placed half the known size in from the edge that is
reliably seen: the far (+y) edge, and the inner side (the one nearer x = 0).
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    pad_center: dict
    x_range: list
    y_range: list
    evidence: str


def run(
    ctx: NodeContext,
    cloud: Any = None,
    size_x_m: float = 0.07,
    size_y_m: float = 0.13,
    tol_m: float = 0.006,
) -> Output:
    pts = np.asarray((cloud or {}).get("points", []), dtype=np.float64).reshape(-1, 3)
    if len(pts) < 50:
        raise RuntimeError(f"pad cloud too small: {len(pts)} points")
    x_lo, x_hi = np.percentile(pts[:, 0], [0.5, 99.5])
    y_lo, y_hi = np.percentile(pts[:, 1], [0.5, 99.5])
    notes = []
    cx = 0.5 * (x_lo + x_hi)
    if (x_hi - x_lo) < size_x_m - tol_m:
        cx = x_lo + 0.5 * size_x_m if cx > 0 else x_hi - 0.5 * size_x_m
        notes.append(f"x extent {1000 * (x_hi - x_lo):.0f} mm short; centre from the inner edge")
    cy = 0.5 * (y_lo + y_hi)
    if (y_hi - y_lo) < size_y_m - tol_m:
        cy = y_hi - 0.5 * size_y_m
        notes.append(f"y extent {1000 * (y_hi - y_lo):.0f} mm short; centre from the far edge")
    z = float(np.median(pts[:, 2]))
    ev = (f"pad x [{x_lo:.4f}, {x_hi:.4f}] y [{y_lo:.4f}, {y_hi:.4f}] -> centre ({cx:.4f}, {cy:.4f}) "
          f"top z {z:.4f}" + ("; " + "; ".join(notes) if notes else ""))
    logger.info("pad", extra={"data": {"cx": cx, "cy": cy, "x": [x_lo, x_hi], "y": [y_lo, y_hi], "notes": notes}})
    return {"pad_center": {"x": float(cx), "y": float(cy), "z": z}, "x_range": [float(x_lo), float(x_hi)],
            "y_range": [float(y_lo), float(y_hi)], "evidence": ev}
