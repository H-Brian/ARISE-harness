"""After closing and lifting: is the rim between the jaws? Read the measured finger gap (from the finger joints).
A closed-on-nothing hand read 0.0498-0.0512 m; a hand holding a bowl wall read 0.0533-0.0631 m over 70 lifts."""
import logging
from typing import Any, TypedDict

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    finger_gap_m: float


def run(ctx, arm_id: int = 0, min_gap_m: float = 0.0522) -> Output:
    st = ctx.tool("robot.get_gripper_state", arm_id=int(arm_id))
    gap = float(st.get("finger_gap_m", 0.0))
    log.info("grip", extra={"data": {"finger_gap_m": gap, "state": {k: v for k, v in st.items() if k != "finger_link_positions"}}})
    if gap < min_gap_m:
        raise RuntimeError(f"grasp missed: finger gap {gap * 1000:.1f} mm < {min_gap_m * 1000:.1f} mm")
    return {"route": "held", "finger_gap_m": gap}
