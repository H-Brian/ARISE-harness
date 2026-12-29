"""Decide from the measured finger opening whether the fingers closed on something.

The arm's public proprio state ends with the two finger joint positions; their
difference is the jaw opening. A jaw that closed (almost) all the way has
nothing between its fingers (missed); a jaw stopped part-way is holding the
neck (~1.5 cm).
"""

from __future__ import annotations

import logging
from typing import TypedDict

from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    fraction: float


def run(ctx: NodeContext, empty_below_m: float = 0.005) -> Output:
    import numpy as np
    obs = ctx.tool("robot.get_observation")
    arm = obs["arms"][0]
    prop = np.asarray(arm.get("proprio_state"), dtype=float).ravel()
    frac = float(abs(prop[-2] - prop[-1])) if prop.size >= 2 else 0.0
    route = "held" if frac > empty_below_m else "missed"
    logger.info("grip", extra={"data": {"fraction": frac, "route": route}})
    return {"route": route, "fraction": frac}
