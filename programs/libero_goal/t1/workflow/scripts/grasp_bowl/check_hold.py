"""Check the rim is between the pads after the lift (verifying-grasps, specialised).

Reads the finger joints from the arm state of a fresh observation: closed on
nothing the pads stop at 1.6 mm (measured); closed on the bowl wall they stay ~7 mm apart.
"""
from typing import Any, TypedDict
import logging

import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    held: bool
    finger_width_m: float


def run(ctx: NodeContext, observation: Any, min_width_m: float = 0.004) -> Output:
    arm = (observation.get("arms") or [{}])[0]
    prop = np.asarray(arm.get("proprio_state", []), dtype=float)
    width = float(abs(prop[-2]) + abs(prop[-1])) if prop.size >= 2 else -1.0
    ee = arm.get("ee_pose", {}).get("position", {})
    log.info("hold", extra={"data": {"finger_width_m": width, "ee": ee}})
    if width < min_width_m:
        raise RuntimeError(f"grasp missed: finger width {width * 1000:.1f} mm < {min_width_m * 1000:.1f} mm after lift")
    return {"held": True, "finger_width_m": width}
