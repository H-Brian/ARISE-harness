"""Choose how far to lean the fingers for one pick-and-place, from how far out the part or its destination lies.

A top-down Panda hand reaching low and far from the arm's column (over ~0.75 m) needs its shoulder-to-wrist distance at the maximum; the descent then
carries the elbow through its stretched pose and it ends against its stop, from
where it can no longer move inwards (measured: the carry stalls with the elbow at
its upper limit). Leaning the fingers out by ``tilt_deg`` pulls the wrist in by
~0.21 m x sin(tilt) and keeps the elbow bent. The lean is kept through the carry
and the release, so the part, gripped level, stays level; parts within reach are
handled straight down (0 deg), where a lean would only fold the arm further.
"""
import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    tilt_deg: float
    radius_m: float


def run(ctx: NodeContext, part: dict, dest: dict | None = None, far_m: float = 0.75,
        tilt_deg: float = 12.0) -> Output:
    # the lean must be the same at the pick and at the place, so the farther of the two decides
    r = max(float(np.hypot(float(p["x"]), float(p["y"]))) for p in (part, dest) if p is not None)
    t = float(tilt_deg) if r > far_m else 0.0
    logger.info("tilt", extra={"data": {"radius_m": r, "tilt_deg": t}})
    return {"tilt_deg": t, "radius_m": r}
