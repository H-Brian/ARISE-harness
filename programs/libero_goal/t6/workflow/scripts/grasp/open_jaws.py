"""Open the jaws only as wide as the box needs (picking-objects-by-axis rule).

Jaw opening = measured width across the jaws + 2 x clearance (6 mm per side), clipped to the
hand's span. Wide-open fingers (8 cm) sweep into whatever stands next to the
part: with the bowl ~10 cm from the box they pushed the bowl ~3 cm aside on
the descent, and the box was then released over where the bowl had been.
"""
import logging
from typing import Any, TypedDict

logger = logging.getLogger(__name__)


class Output(TypedDict):
    fraction: float


def run(ctx: Any, jaw_width_m: float, clearance_m: float = 0.006, span_m: float = 0.08,
        min_fraction: float = 0.5, settle_steps: int = 10) -> Output:
    frac = min(1.0, max(min_fraction, (float(jaw_width_m) + 2.0 * clearance_m) / span_m))
    ctx.tool("robot.set_grip", fraction=float(frac), settle_steps=int(settle_steps))
    logger.info("jaws", extra={"data": {"fraction": frac, "box_width": jaw_width_m}})
    return {"fraction": frac}
