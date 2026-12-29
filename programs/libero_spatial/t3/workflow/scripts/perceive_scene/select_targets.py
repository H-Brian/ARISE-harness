"""Pick the bowl-on-the-cookie-box blob and the plate blob from the height-band candidates.

Vision only: both inputs are perceive_by_height outputs over the agentview depth image.
  * bowl  : a ~10.7 cm round blob standing 5-9 cm above the table (the cookie box raises it;
            the second bowl sits on the cabinet, far above the band).
  * plate : a ~13 cm round blob only 1-3 cm tall.
"""
import logging
from typing import Any, TypedDict

from gap import NodeContext

log = logging.getLogger(__name__)

BOWL_HEIGHT_M = 0.0505   # akita bowl body-frame z bounds 0.0016 .. 0.0521 (briefing)


class Output(TypedDict):
    exit: str
    bowl_center: dict
    bowl_top_z: float
    plate_center: dict
    plate_top_z: float
    surface_z: float
    bowl_base_z: float
    evidence: str


def _pick(cands: list, lo: float, hi: float, hmin: float, hmax: float) -> dict | None:
    ok = [c for c in cands or []
          if lo <= c["length_m"] <= hi and lo <= c["width_m"] <= hi and hmin <= c["height_m"] <= hmax]
    return max(ok, key=lambda c: c["n_points"]) if ok else None


def run(ctx: NodeContext, bowl: dict, plate: dict) -> Output:
    b = _pick(bowl.get("candidates"), 0.08, 0.135, 0.05, 0.10)
    p = _pick(plate.get("candidates"), 0.10, 0.165, 0.008, 0.035)
    empty = {"x": 0.0, "y": 0.0, "z": 0.0}
    if b is None or p is None:
        ev = f"bowl={'ok' if b else 'missing'} plate={'ok' if p else 'missing'}"
        log.info("select_failed", extra={"data": {"evidence": ev}})
        return {"exit": "not_found", "bowl_center": empty, "bowl_top_z": 0.0, "plate_center": empty,
                "plate_top_z": 0.0, "surface_z": 0.0, "bowl_base_z": 0.0, "evidence": ev}
    surf_b = b["center"]["z"] - 0.5 * b["height_m"]
    surf_p = p["center"]["z"] - 0.5 * p["height_m"]
    surface = 0.5 * (surf_b + surf_p)
    out = {"exit": "found",
           "bowl_center": {"x": b["center"]["x"], "y": b["center"]["y"], "z": surf_b},
           "bowl_top_z": surf_b + b["height_m"],
           "plate_center": {"x": p["center"]["x"], "y": p["center"]["y"], "z": surf_p},
           "plate_top_z": surf_p + p["height_m"],
           "surface_z": surface,
           # the blob only sees the upper walls; the base is the rim minus the bowl height (5.05 cm)
           "bowl_base_z": surf_b + b["height_m"] - BOWL_HEIGHT_M,
           "evidence": f"bowl {b['length_m']:.3f}x{b['width_m']:.3f} h{b['height_m']:.3f}; "
                       f"plate {p['length_m']:.3f}x{p['width_m']:.3f} h{p['height_m']:.3f}"}
    log.info("targets", extra={"data": out})
    return out
