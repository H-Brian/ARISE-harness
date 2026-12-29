"""Close the jaws on the bread only a few millimetres past its width.

Measured on this hand: the inner faces of the fingers stand about 0.045 m x the
grip fraction from the TCP (fraction 1: 4.5 cm each side). Closing to 0 drives
the fingers 3-4 cm into a 6-8 cm bread; the contact solver then holds that
penetration, the bread twists in the jaws, and when the jaws open it is thrown
out of the basket (seeds 8500068, 8500088). So the command is the bread's
half-width (from the wrist camera) less ``squeeze_m``, capped at ``max_fraction``
so an over-estimated width still grips.
"""

from __future__ import annotations

import logging
from typing import TypedDict

from gap import NodeContext

logger = logging.getLogger(__name__)
INNER_PER_FRACTION_M = 0.045


class Output(TypedDict):
    fraction: float
    frames: int


def run(ctx: NodeContext, arm_id: int, width_m: float, squeeze_m: float = 0.008,
        max_fraction: float = 0.55) -> Output:
    f = (0.5 * float(width_m) - squeeze_m) / INNER_PER_FRACTION_M
    f = float(min(max_fraction, max(0.0, f)))
    r = ctx.tool("robot.set_grip", arm_id=int(arm_id), fraction=f)
    logger.info("close_gentle", extra={"data": {"width_m": width_m, "fraction": f}})
    return {"fraction": f, "frames": int(r.get("frames", 0))}
