"""Pick the cream cheese and the bowl out of the height-band survey by SIZE.

The survey (perceive_by_height over the whole agentview depth) returns one
summary per blob standing on the table. Neither object is picked by colour or
by name: the cream cheese is the small flat box (~8 x 4 cm footprint, ~2 cm
tall), the bowl the round ~10 cm footprint ~5 cm tall. Every value here comes
from the camera's depth; nothing is read from the simulator.
"""
import logging
import math
from typing import Any, TypedDict

logger = logging.getLogger(__name__)


class Output(TypedDict):
    cheese_center: dict
    bowl_center: dict
    cheese_summary: dict
    bowl_summary: dict


def _score(c: dict, length: tuple, width: tuple, height: tuple) -> float:
    """0 inside every range, else the summed relative overshoot."""
    s = 0.0
    for key, (lo, hi) in (("length_m", length), ("width_m", width), ("height_m", height)):
        v = float(c[key])
        if v < lo:
            s += (lo - v) / lo
        elif v > hi:
            s += (v - hi) / hi
    return s


def run(
    ctx: Any,
    candidates: list,
    tall_candidates: Any = None,
    cheese_length_m: Any = (0.055, 0.105),
    cheese_width_m: Any = (0.025, 0.065),
    cheese_height_m: Any = (0.008, 0.032),
    bowl_length_m: Any = (0.075, 0.140),
    bowl_width_m: Any = (0.070, 0.140),
    bowl_height_m: Any = (0.030, 0.075),
    # footprint of the bowl's upper wall (band above 26 mm) is the rim diameter
    max_score: float = 0.35,
) -> Output:
    cands = [c for c in (candidates or []) if int(c.get("n_points", 0)) >= 60]
    if not cands:
        raise RuntimeError("survey found no blobs above the table")
    cheese = min(cands, key=lambda c: _score(c, tuple(cheese_length_m), tuple(cheese_width_m), tuple(cheese_height_m)))
    cs = _score(cheese, tuple(cheese_length_m), tuple(cheese_width_m), tuple(cheese_height_m))
    tall = [c for c in (tall_candidates or []) if int(c.get("n_points", 0)) >= 60]
    rest = tall or [c for c in cands if c is not cheese]
    if not rest:
        raise RuntimeError("no blob left for the bowl")
    bowl = min(rest, key=lambda c: _score(c, tuple(bowl_length_m), tuple(bowl_width_m), tuple(bowl_height_m)))
    bs = _score(bowl, tuple(bowl_length_m), tuple(bowl_width_m), tuple(bowl_height_m))
    summary = [(round(c["center"]["x"], 3), round(c["center"]["y"], 3), round(c["length_m"], 3),
                round(c["width_m"], 3), round(c["height_m"], 3)) for c in cands + tall]
    logger.info("select", extra={"data": {"cheese_score": cs, "bowl_score": bs, "candidates": summary}})
    if cs > max_score or bs > max_score:
        raise RuntimeError(f"no blob matches: cheese score {cs:.2f}, bowl score {bs:.2f}; blobs={summary}")
    d = math.hypot(cheese["center"]["x"] - bowl["center"]["x"], cheese["center"]["y"] - bowl["center"]["y"])
    logger.info("pair", extra={"data": {"cheese_bowl_dist_m": d}})
    return {"cheese_center": cheese["center"], "bowl_center": bowl["center"],
            "cheese_summary": cheese, "bowl_summary": bowl}
