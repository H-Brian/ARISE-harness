"""Prefer the bowl as re-seen after the grasp; fall back to the first look.

The grasp descent can nudge the bowl (a finger brushes its rim when the box
lies close to it), so the release targets the bowl as the wrist camera sees it
from the lifted pose. If that look found nothing bowl-sized near the first
estimate, the first estimate is used.
"""
import logging
import math
from typing import Any, TypedDict

logger = logging.getLogger(__name__)


class Output(TypedDict):
    bowl_obb: dict
    shift_m: float
    source: str


def run(ctx: Any, first_obb: dict, route: str = "not_found", fresh_obb: Any = None, length_m: Any = 0.0,
        width_m: Any = 0.0, max_shift_m: float = 0.08, size_range_m: Any = (0.08, 0.135)) -> Output:
    obb = fresh_obb if isinstance(fresh_obb, dict) and fresh_obb.get("center") else None
    ok = bool(obb) and route == "found"
    shift = -1.0
    if ok:
        lo, hi = size_range_m
        L, W = float(length_m or 0.0), float(width_m or 0.0)
        shift = math.hypot(obb["center"]["x"] - first_obb["center"]["x"], obb["center"]["y"] - first_obb["center"]["y"])
        ok = lo <= L <= hi and lo <= W <= hi and shift <= max_shift_m
    logger.info("bowl", extra={"data": {"fresh_ok": ok, "shift_m": shift,
                                        "fresh": (obb or {}).get("center"), "first": first_obb["center"]}})
    return {"bowl_obb": obb if ok else first_obb, "shift_m": shift, "source": "fresh" if ok else "first"}
