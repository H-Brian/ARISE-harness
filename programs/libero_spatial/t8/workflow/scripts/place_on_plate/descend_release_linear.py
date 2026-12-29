"""Lower onto the plate, open, retreat (adapted transporting-objects descend_release_linear).

Straight Cartesian descent at the carried rotation to the drop pose, a short
partial-open settle so the bowl lands, then a straight-up retreat so the fingers clear
the rim without dragging it.
"""
import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    released: bool


def run(ctx: NodeContext, place_pose: dict, retreat_pose: dict, open_settle_steps: int = 6, hold_steps: int = 4,
        release_fraction: float = 0.75) -> Output:
    notes = []
    try:
        ctx.tool("robot.go_to_pose_cartesian", pose=place_pose)
    except Exception as exc:  # noqa: BLE001 - a short stop above the plate still drops onto it
        notes.append(str(exc)[:160])
    # Release to a partial opening only: the jaws straddle a 3 mm wall, and a
    # full open lets both fingers end up inside the bowl and wedge it from the
    # inside (measured: the bowl rose with the retreat).
    ctx.tool("robot.set_grip", fraction=float(release_fraction), settle_steps=int(open_settle_steps))
    # the hand's jaw command is incremental: 0.5 holds the opening reached
    ctx.tool("robot.set_grip", fraction=0.5, settle_steps=int(hold_steps))
    ps = np.asarray(ctx.tool("robot.get_observation")["arms"][0]["proprio_state"], dtype=float).ravel()
    notes.append(f"jaw width after release {ps[-2] - ps[-1]:.4f}")
    try:
        ctx.tool("robot.go_to_pose_cartesian", pose=retreat_pose)
    except Exception as exc:  # noqa: BLE001
        notes.append(str(exc)[:160])
    log.info("release", extra={"data": {"notes": notes}})
    return {"released": True}
