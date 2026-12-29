"""Did the jaws close on the handle? Read the finger joint positions.

Closed on the 0.032 m handle the two finger joints sit near +/-0.016 m; closed on
nothing they meet near 0. Returns route ``held`` or ``missed`` (the workflow
retries the pick once on ``missed``).
"""

import logging
from typing import TypedDict

from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    finger_gap_m: float


def run(ctx: NodeContext, min_gap_m: float = 0.012) -> Output:
    obs = ctx.tool("robot.get_observation")
    prop = list(obs["arms"][0]["proprio_state"])
    gap = abs(float(prop[-2])) + abs(float(prop[-1]))
    route = "held" if gap >= min_gap_m else "missed"
    log.info("hold", extra={"data": {"finger_gap_m": gap, "route": route}})
    return {"route": route, "finger_gap_m": gap}
