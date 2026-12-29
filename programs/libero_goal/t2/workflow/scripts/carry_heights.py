"""Hand heights for carrying and setting down the held bottle.

The bottle hangs from the fingertips by (fingertip z at grasp - perceived bottle base
z). Carry it with its base ``clearance`` above the perceived cabinet top, and
release it when its base is ``release_gap`` above that top.
"""

from __future__ import annotations

import logging
from typing import TypedDict

from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    hang: float
    carry_z: float
    release_z: float


def run(ctx: NodeContext, tip_at_grasp: list, bottle_base_z: float, cabinet_top_z: float,
        clearance: float = 0.03, release_gap: float = 0.01) -> Output:
    grasp_z = float(tip_at_grasp[2])
    hang = grasp_z - float(bottle_base_z)
    out = {"hang": hang, "carry_z": float(cabinet_top_z) + hang + clearance,
           "release_z": float(cabinet_top_z) + hang + release_gap}
    logger.info("heights", extra={"data": out})
    return out
