"""Choose the next bread to carry, the arm that carries it and where it goes in the basket.

Everything here follows from what the head camera saw (``perceive_scene``):
a bread still standing on the table outside the basket is a bread to carry.
The nearer arm takes it (left arm for x < 0, right arm for x > 0).

Every bread goes to the centre of the basket (``slot_offset_m`` = 0): the second
is set down on the first. Measured alternatives were worse: with two slots side
by side (2.5-4 cm off the centre) a bread lands on the basket's sloping wall or
half on the other bread, and that contact throws breads and basket around. The slot bookkeeping and a pass
budget persist across loop passes in a per-episode scratch file (scripts are
re-imported every visit), keyed by the trial's trace directory.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

logger = logging.getLogger(__name__)

_MAX_PASSES = 5          # pick/place cycles per episode (2 breads + retries)
_FRAME_RESERVE = 150     # do not start another cycle with fewer frames left than this


class Output(TypedDict):
    route: str
    target_x: float
    target_y: float
    target_yaw: float
    target_height: float
    target_width: float
    arm_id: int
    place_x: float
    place_y: float
    basket_yaw: float
    basket_rim: float
    basket_contents: float
    basket_x: float
    basket_y: float
    basket_half_a: float
    basket_half_b: float
    basket_region_yaw: float
    n_remaining: int
    pass_index: int


def _state_path(ctx: NodeContext) -> str:
    trace = getattr(ctx, "_trace", None)
    out_dir = getattr(trace, "_output_dir", None) if trace is not None else None
    tag = (hashlib.sha1(str(out_dir).encode()).hexdigest()[:12]
           if out_dir is not None else f"pid{os.getpid()}")
    return os.path.join(tempfile.gettempdir(), f".gap_bread_basket_{tag}.json")


def _load(path: str) -> dict:
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:  # noqa: BLE001 - first pass
        return {}


def run(ctx: NodeContext, breads: list, basket: dict, slot_offset_m: float = 0.0) -> Output:
    path = _state_path(ctx)
    state = _load(path)
    passes = int(state.get("passes", 0)) + 1
    if "n_initial" not in state:
        state["n_initial"] = len(breads)
        state["used"] = []
    used = list(state.get("used", []))

    frames = ctx.tool("robot.get_frame_count")
    left = int(frames["frame_limit"]) - int(frames["frames"])

    bc = np.array([basket["center"]["x"], basket["center"]["y"]])
    u = np.array([np.cos(basket["yaw"]), np.sin(basket["yaw"])])
    if u[0] < 0:
        u = -u                                  # +slot is the right-hand (x > 0) one
    route = "found" if breads else "none"
    if breads and passes > _MAX_PASSES:
        logger.warning("pass budget %d spent with %d bread(s) still outside", _MAX_PASSES, len(breads))
        route = "none"
    if breads and left < _FRAME_RESERVE:
        logger.warning("only %d frames left; not starting another cycle", left)
        route = "none"

    target: dict[str, Any] = {}
    arm_id = 1
    place = bc
    if route == "found":
        # Nearest-to-its-arm-side bread first is arbitrary; take the one nearest the basket.
        target = min(breads, key=lambda b: float(np.hypot(b["center"]["x"] - bc[0], b["center"]["y"] - bc[1])))
        arm_id = 0 if target["center"]["x"] < 0 else 1
        if int(state["n_initial"]) <= 1:
            slot = 0
        else:
            pref = -1 if arm_id == 0 else 1
            free = [s for s in (pref, -pref) if s not in used]
            slot = free[0] if free else pref
        place = bc + slot * slot_offset_m * u
        state["pending_slot"] = slot
        state["used"] = used + [slot]
    state["passes"] = passes
    try:
        with open(path, "w") as f:
            json.dump(state, f)
    except OSError as exc:
        logger.warning("could not persist loop state: %s", exc)
    logger.info("select_next", extra={"data": {
        "pass": passes, "route": route, "n_breads": len(breads), "frames_left": left,
        "arm_id": arm_id, "place_xy": [float(place[0]), float(place[1])], "used": state["used"]}})
    tc = target.get("center", {"x": 0.0, "y": 0.0})
    return {"route": route, "target_x": float(tc["x"]), "target_y": float(tc["y"]),
            "target_yaw": float(target.get("yaw", 0.0)), "target_height": float(target.get("height_m", 0.0)),
            "target_width": float(target.get("width_m", 0.0)), "arm_id": arm_id,
            "place_x": float(place[0]), "place_y": float(place[1]),
            "basket_yaw": float(basket.get("yaw", 0.0)), "basket_rim": float(basket.get("rim_height_m", 0.09)),
            "basket_contents": float(basket.get("contents_top_m", 0.02)),
            "basket_x": float(bc[0]), "basket_y": float(bc[1]),
            "basket_half_a": float(basket.get("half_a_m", 0.11)), "basket_half_b": float(basket.get("half_b_m", 0.11)),
            "basket_region_yaw": float(basket.get("region_yaw", 0.0)),
            "n_remaining": len(breads), "pass_index": passes}
