"""Measure where the held peg really sits in the hand (measuring-held-tool-axis, specialised): right after the
lift the hand camera looks down along the jaws at the bar's top face; a line through that face gives the bar's
heading and pitch in the TCP frame and its across-centre, the axis half a width below. The grasp-time prior
(where the perceived peg was when the jaws closed) supplies the head's distance along the bar and is the
fallback when the face is not seen cleanly (source = prior)."""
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
    head_in_tcp: list
    axis_in_tcp: list
    source: str
    evidence: str


def run(ctx: NodeContext, head_prior: Any, axis_prior: Any, peg_half_width: float, camera: str = "hand_camera",
        width_tol_m: float = 0.010, max_tilt_deg: float = 6.0, max_pitch_deg: float = 15.0, blend_trailing: float = 0.5,
        blend_leading: float = 0.75, min_top_points: int = 8000, arm_id: int = 0) -> Output:
    hp = [float(v) for v in head_prior]
    ap = [float(v) for v in axis_prior]
    obs = ctx.tool("robot.get_observation")
    T = pv.ee_matrix(ctx, arm_id)
    cam = pv.cam_by_name(obs, camera)
    m = pv.measure_held(cam, T, float(peg_half_width), hp[1], head_prior=hp, axis_prior=ap) if cam is not None else {"found": False,
                                                                                       "why": "no camera"}
    why = None
    if not m.get("found"):
        why = m.get("why")
    elif m["top_points"] < min_top_points:
        why = f"only {m['top_points']} top-face points"
    elif abs(m["yaw_deg"]) > max_tilt_deg or abs(m["pitch_deg"]) > max_pitch_deg:
        why = f"implausible tilt yaw {m['yaw_deg']:.1f} / pitch {m['pitch_deg']:.1f} deg"
    if why is not None:
        log.info("held_prior", extra={"data": {"why": why}})
        return {"route": "measured", "head_in_tcp": hp, "axis_in_tcp": ap, "source": "prior",
                "evidence": f"kept the grasp prior: {why}"}
    # sideways (offset at the head and heading) is extrapolated from the stretch of top face the camera sees -
    # short behind the jaws when the head leads away from the camera (+y), long when it points past it (-y);
    # blended with the grasp prior by how well each predicted the head across 200 development grasps
    w = blend_trailing if hp[1] > 0 else blend_leading
    head = [float(v) for v in m["head_in_tcp"]]
    axis = [float(v) for v in m["axis_in_tcp"]]
    head[0] = w * head[0] + (1.0 - w) * hp[0]
    ax_x = w * axis[0] / abs(axis[1]) + (1.0 - w) * ap[0] / abs(ap[1])
    axis = [ax_x * abs(axis[1]), axis[1], axis[2]]
    nrm = float(np.linalg.norm(axis))
    axis = [v / nrm for v in axis]
    log.info("held", extra={"data": pv.jsonable(m)})
    return {"route": "measured", "head_in_tcp": head, "axis_in_tcp": axis, "source": "measured",
            "evidence": f"head in TCP {np.round(head, 4).tolist()} (prior {np.round(hp, 4).tolist()}), bar yaw "
                        f"{m['yaw_deg']:.2f} deg, pitch {m['pitch_deg']:.2f} deg in the hand from "
                        f"{m['top_points']} top-face points (across: {m['across']})"}
