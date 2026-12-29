"""Close (or open) the jaws and read back how far they closed.

Closing reports ``route = held`` when the jaw opening came to rest inside the
band the target part allows (a part between the pads stops the jaws above the
mechanical stop - verifying-grasps' jaw-gap check) and ``empty`` otherwise.
Opening always reports ``open``.
"""
import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    fraction: float


def run(ctx: NodeContext, close: bool = True, settle_steps: int = 15,
        min_fraction: float = 0.2, max_fraction: float = 0.8) -> Output:
    if close:
        ctx.tool("robot.close_gripper", settle_steps=int(settle_steps))
    else:
        ctx.tool("robot.open_gripper", settle_steps=int(settle_steps))
    arm = ctx.tool("robot.get_observation")["arms"][0]
    q = np.asarray(arm.get("proprio_state", []), dtype=float).ravel()
    # jaw gap from the two finger joint readings (each finger travels 0..0.04 m)
    width = float(q[-2] - q[-1]) if len(q) >= 2 else float("nan")
    frac = width / 0.08 if np.isfinite(width) else float(arm.get("gripper_fraction", 0.0))
    if not close:
        route = "open"
    else:
        route = "held" if min_fraction <= frac <= max_fraction else "empty"
    logger.info("grip", extra={"data": {"close": close, "fraction": frac, "route": route, "reported": arm.get("gripper_fraction")}})
    return {"route": route, "fraction": frac}
