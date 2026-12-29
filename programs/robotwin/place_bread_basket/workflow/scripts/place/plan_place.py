"""Release poses over the basket for the bread in hand.

The bread is carried to its place (``place_x``, ``place_y``, the basket's centre) at the carry
height - clear of the rim with the fingertips, which hang ``fingertip_below_tcp_m`` below the TCP
- turned so the jaw axis lies along the basket's long axis (the open fingers then have the most
room), and set down until its underside is ``drop_gap_m`` above what already lies in the basket
(``basket_contents``: the floor, or the top of the bread placed before), with the fingertips at
least ``finger_gap_m`` above it too. Then the jaws open. Dropped from the rim instead, a bread
landing on the other one set both and the basket flying in 6 of 60 episodes.
Of the two jaw directions along the basket axis the one nearer the current one is taken, so the
wrist turns at most a quarter turn in transit.
"""

from __future__ import annotations

import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext

logger = logging.getLogger(__name__)
TABLE_Z = 0.74


class Output(TypedDict):
    place_yaw: float
    above_tcp: list
    release_tcp: list
    retreat_tcp: list


def _wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def run(ctx: NodeContext, place_x: float, place_y: float, basket_yaw: float, basket_rim: float,
        close_yaw: float, grasp_height_m: float, bread_height_m: float, basket_contents: float = 0.02,
        hang_m: float = -1.0, carry_tcp_z: float = 0.93, drop_gap_m: float = 0.012,
        finger_gap_m: float = 0.006, fingertip_below_tcp_m: float = 0.035,
        max_rim_m: float = 0.11) -> Output:
    yaw = float(basket_yaw)
    if abs(_wrap(yaw - close_yaw)) > np.pi / 2:
        yaw += np.pi
    yaw = _wrap(yaw)
    rim = min(float(basket_rim), max_rim_m)
    hang = float(hang_m) if hang_m > 0 else float(grasp_height_m)   # TCP height above the bread's underside
    carry = max(carry_tcp_z, TABLE_Z + rim + hang + 0.04, TABLE_Z + rim + fingertip_below_tcp_m + 0.04)
    x, y = float(place_x), float(place_y)
    floor_z = TABLE_Z + min(float(basket_contents), rim)
    rel = floor_z + max(drop_gap_m + hang, finger_gap_m + fingertip_below_tcp_m)
    out = {"place_yaw": yaw, "above_tcp": [x, y, carry], "release_tcp": [x, y, rel],
           "retreat_tcp": [x, y, carry]}
    logger.info("plan_place", extra={"data": dict(out, contents=basket_contents, rim=basket_rim, hang=hang)})
    return out
