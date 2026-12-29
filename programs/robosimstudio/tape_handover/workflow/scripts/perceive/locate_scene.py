"""Locate the tape ring (left wrist + scene camera) and the open top drawer (right wrist + scene camera).

Promptless depth geometry (perceiving-objects-by-height / locating-fixture-faces style): the ring is the
ring-sized blob 8-45 mm above the fitted mat plane, its circle fitted on its top face; the drawer is read
from the box housing's flat top, the drawer floor and the front panel.
"""
import os
import sys
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common"))
import gaplib as G  # noqa: E402


class Output(TypedDict):
    route: str
    tape: dict
    drawer: dict
    evidence: str


TAPE_REGION = (0.22, 0.47, -0.26, 0.03)


def run(ctx: NodeContext, observation: Any = None) -> Output:
    obs = observation or ctx.tool("robot.get_observation")
    tapes = []
    for cn in ("left_wrist", "zed_left"):
        cam = G.camera(obs, cn)
        if cam is None:
            continue
        r = G.find_ring(cam, TAPE_REGION)
        if r.get("route") == "found":
            r["camera"] = cn
            tapes.append(r)
    drawers = []
    for cn in ("right_wrist", "zed_left"):
        cam = G.camera(obs, cn)
        if cam is None:
            continue
        try:
            d = G.find_drawer(cam)
        except Exception as exc:  # noqa: BLE001
            d = {"route": "not_found", "evidence": f"{cn}: {exc}"}
        if d.get("route") == "found":
            d["camera"] = cn
            drawers.append(d)
    if not tapes or not drawers:
        return {"route": "not_found", "tape": tapes[0] if tapes else {}, "drawer": drawers[0] if drawers else {},
                "evidence": f"tape seen by {len(tapes)} camera(s), drawer by {len(drawers)}"}
    tape = tapes[0]
    drawer = drawers[0]
    ev = f"tape: {tape['evidence']} [{tape['camera']}]; drawer: {drawer['evidence']} [{drawer['camera']}]"
    if len(tapes) > 1:
        ev += f"; tape cameras disagree by {np.linalg.norm(np.subtract(tapes[0]['center'][:2], tapes[1]['center'][:2])) * 1000:.1f} mm"
    if len(drawers) > 1:
        ev += f"; drawer front x disagree {abs(drawers[0]['housing_front_x'] - drawers[1]['housing_front_x']) * 1000:.1f} mm"
    return {"route": "found", "tape": tape, "drawer": drawer, "evidence": ev}
