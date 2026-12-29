"""Decide from the two fin headings whether the knob turned far enough.

The fin heading is an axis (defined mod 180 deg). The knob only travels
CCW from its off stop, about 0..120 deg, so the difference now - before is
wrapped into [-60, 120): a reading just below zero is "not moved", anything
up to 120 is real CCW travel. Turn-on needs about 30 deg of travel; the gate
asks for min_turn_deg to keep a margin for the heading estimate.
"""
from typing import TypedDict
import logging
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    turned_deg: float
    fin_yaw_deg: float


def run(ctx: NodeContext, yaw_before_deg: float = 0.0, yaw_now_deg: float = 0.0, min_turn_deg: float = 40.0) -> Output:
    d = (float(yaw_now_deg) - float(yaw_before_deg) + 60.0) % 180.0 - 60.0
    route = "turned" if d >= min_turn_deg else "not_turned"
    log.info("judge", extra={"data": {"turned_deg": d, "route": route}})
    return {"route": route, "turned_deg": float(d), "fin_yaw_deg": float(yaw_now_deg)}
