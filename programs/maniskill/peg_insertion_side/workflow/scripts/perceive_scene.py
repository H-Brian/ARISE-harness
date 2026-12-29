"""Localise the peg (hand camera, by height above the table + the peg's own two colours for the head end) and
the box's front face with its hole (fixed base camera, face plane from depth, hole = the hole-shaped gap in the
face). Everything from one still observation; no simulator state."""
import os
import sys
from typing import Any, TypedDict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import logging  # noqa: E402

import numpy as np  # noqa: E402
import pegvision as pv  # noqa: E402
from gap import NodeContext  # noqa: E402

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    peg: dict
    hole: dict
    peg_center: list
    peg_axis: list
    peg_half_length: float
    peg_half_width: float
    hole_entrance: list
    hole_axis: list
    evidence: str


def _flat(route: str, peg: dict, hole: dict, ev: str) -> Output:
    g = lambda d, k, n: [float(v) for v in d[k]] if k in d else [0.0] * n  # noqa: E731
    return {"route": route, "peg": peg, "hole": hole, "peg_center": g(peg, "center", 3), "peg_axis": g(peg, "axis", 3),
            "peg_half_length": float(peg.get("half_length", 0.0)), "peg_half_width": float(peg.get("half_width", 0.0)),
            "hole_entrance": g(hole, "entrance", 3), "hole_axis": g(hole, "axis", 3), "evidence": ev}


def run(ctx: NodeContext, peg_camera: str = "hand_camera", hole_camera: str = "base_camera",
        half_length_range: Any = (0.075, 0.135), half_width_range: Any = (0.012, 0.028),
        hole_size_tol_m: float = 0.006) -> Output:
    obs = ctx.tool("robot.get_observation")
    peg = None
    tried = []
    for name in (peg_camera, hole_camera):
        cam = pv.cam_by_name(obs, name)
        if cam is None:
            tried.append(f"{name}: no camera")
            continue
        p = pv.find_peg(cam)
        if not p.get("found"):
            tried.append(f"{name}: {p.get('why')}")
            continue
        ok = (half_length_range[0] <= p["half_length"] <= half_length_range[1]
              and half_width_range[0] <= p["half_width"] <= half_width_range[1])
        if not ok:
            tried.append(f"{name}: size {p['half_length'] * 1000:.0f}x{p['half_width'] * 1000:.0f} mm out of range")
            continue
        p["camera"] = name
        peg = p
        break
    if peg is None:
        raise RuntimeError("not_found: peg: " + "; ".join(tried))
    cam = pv.cam_by_name(obs, hole_camera)
    h = pv.find_hole(cam) if cam is not None else {"found": False, "why": "no base camera"}
    if not h.get("found"):
        raise RuntimeError(f"not_found: hole: {h.get('why')}")
    expect = 2.0 * (peg["half_width"] + 0.003)
    size_ok = abs(h["hole_w"] - expect) < hole_size_tol_m and abs(h["hole_h"] - expect) < hole_size_tol_m
    hole = {"entrance": h["hole_center"], "axis": h["axis"], "right": h["face_right"], "width": h["hole_w"],
            "height": h["hole_h"], "face_top": h["face_top"], "face_width": h["face_width"],
            "size_matches_peg": bool(size_ok), "pixel_m": h["pixel_m"]}
    log.info("scene", extra={"data": pv.jsonable({"peg": peg, "hole": hole})})
    ev = (f"peg ({peg['camera']}) centre {np.round(peg['center'], 4).tolist()} heading "
          f"{np.degrees(np.arctan2(peg['axis'][1], peg['axis'][0])):.1f} deg, half length "
          f"{peg['half_length'] * 1000:.1f} mm, half width {peg['half_width'] * 1000:.1f} mm ({peg['head_evidence']}); "
          f"hole entrance {np.round(h['hole_center'], 4).tolist()} axis heading "
          f"{np.degrees(np.arctan2(h['axis'][1], h['axis'][0])):.1f} deg, {h['hole_w'] * 1000:.1f}x"
          f"{h['hole_h'] * 1000:.1f} mm (expected {expect * 1000:.1f})")
    return _flat("found", pv.jsonable(peg), pv.jsonable(hole), ev)
