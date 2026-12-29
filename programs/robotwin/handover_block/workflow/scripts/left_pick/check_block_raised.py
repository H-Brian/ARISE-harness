"""Check by RGB-D that the block hangs in the gripper: its lowest red points rose off the table.

Fails with the measured bottom height when the block is still on the table (missed or slipped grasp).
"""
from __future__ import annotations

import logging
import os
import sys
from typing import TypedDict

import numpy as np
from gap import NodeContext

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
import hb_lib as hb  # noqa: E402

log = logging.getLogger(__name__)


class Output(TypedDict):
    held: bool
    bottom_z: float


def run(ctx: NodeContext, observation: dict, min_rise: float = 0.04, min_points: int = 40) -> Output:
    # all four cameras: a gripper that took the block from behind hides it from the fixed ones
    red, _ = hb.colour_points(observation, "red", cameras=("head_camera", "front_camera", "left_camera", "right_camera"))
    red = red[(red[:, 2] > hb.TABLE_Z + 0.004) & (red[:, 2] < 1.4)]
    if len(red) < min_points:
        raise RuntimeError(f"block not visible: {len(red)} red points")
    bottom = float(np.percentile(red[:, 2], 1))
    log.info("block bottom", extra={"data": {"bottom_z": bottom, "n_red": int(len(red))}})
    if bottom < hb.TABLE_Z + min_rise:
        raise RuntimeError(f"block not raised: bottom z {bottom:.3f} (table {hb.TABLE_Z}, need +{min_rise})")
    return {"held": True, "bottom_z": bottom}
