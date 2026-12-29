"""Drop pose over the pad (transporting-objects drop-pose path, adapted).

The bottle is assumed rigid in the hand. Along the jaw-closing axis the closing
jaws centre it on the gripper centre; across it the bottle keeps the offset
measured at grasp time (perceived bottle axis minus the TCP actually reached).
The TCP is placed so the bottle's axis lands on the pad centre; its height puts
the TCP as far above the bottle's base as it was at the grasp, so the base is
released ``clearance_m`` above the pad top.

If the grasp rotation cannot reach the drop, the hand is turned about the
vertical through the bottle's axis (the bottle hangs upright, so this only
re-aims the jaws; the offset turns with the hand), and the stand-off above the
drop walks down a short ladder; a drop up to 2.2 cm short of the pad centre
(toward the robot) is also offered, since a drop the arm only just reaches can
be planned and still not reached. Each candidate's stand-off and drop are checked
with ``robot.plan_to_pose`` (nothing moves); up to ``max_candidates`` plannable
ones are returned in order of preference for ``execute_drop``.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)

TCP_OFFSET = 0.12
#: (yaw about the bottle's axis [deg], drop shifted toward the robot [m]); the success test allows 3 cm,
#: so a drop 1.5-2 cm short of the centre still counts and asks 1.5-2 cm less reach.
VARIANTS = [(0.0, 0.0), (0.0, 0.015), (20.0, 0.0), (-20.0, 0.0), (0.0, 0.022), (40.0, 0.0), (-40.0, 0.0),
            (60.0, 0.0), (-60.0, 0.0)]
ABOVE_M = [0.07, 0.05, 0.035]


class Output(TypedDict):
    candidates: list
    place_tcp: dict
    offset_xy: list


def _reachable(resp: Any) -> bool:
    return bool(resp.get("reachable", True)) if isinstance(resp, dict) else bool(resp)


def _pose(p: np.ndarray, r: Rotation) -> dict:
    x, y, z, w = r.as_quat()
    return {"position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])},
            "rotation": {"w": float(w), "x": float(x), "y": float(y), "z": float(z)}}


def run(ctx: NodeContext, arm_id: int, bottle_obb: dict, pad_obb: dict, grasp_tcp_actual: dict,
        grasp_rotation: dict, bottle_axis: dict | None = None, clearance_m: float = 0.008,
        max_candidates: int = 5) -> Output:
    q = grasp_rotation
    r0 = Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]])
    closing = r0.apply([0.0, 1.0, 0.0])          # this hand's jaws close along end-pose y
    c_xy = closing[:2] / max(np.linalg.norm(closing[:2]), 1e-6)
    b = bottle_obb["center"]
    axis = bottle_axis or b                      # the wrist camera's re-centred axis when there is one
    off = np.array([axis["x"] - grasp_tcp_actual["x"], axis["y"] - grasp_tcp_actual["y"]])
    off = off - (off @ c_xy) * c_xy  # the closing jaws centre the bottle along the closing axis
    base_to_tcp = float(grasp_tcp_actual["z"]) - (float(b["z"]) - float(bottle_obb["extent"]["z"]))
    pc = pad_obb["center"]
    pad_top = float(pc["z"]) + float(pad_obb["extent"]["z"])
    tried, found = [], []
    for yaw, short in VARIANTS:
        rz = Rotation.from_euler("z", yaw, degrees=True)
        r = rz * r0
        o = rz.apply([off[0], off[1], 0.0])[:2]
        tcp = np.array([pc["x"] - o[0], pc["y"] - o[1] - short, pad_top + base_to_tcp + float(clearance_m)])
        ee = tcp - TCP_OFFSET * r.apply([1.0, 0.0, 0.0])
        for above in ABOVE_M:
            pre = ee + np.array([0.0, 0.0, above])
            ok = False
            try:
                ok = (_reachable(ctx.tool("robot.plan_to_pose", arm_id=int(arm_id), pose=_pose(pre, r)))
                      and _reachable(ctx.tool("robot.plan_to_pose", arm_id=int(arm_id), pose=_pose(ee, r))))
            except Exception as exc:  # a refused plan raises
                logger.info(f"plan_to_pose raised: {exc}")
            tried.append((yaw, short, above, ok))
            if ok:
                found.append({"yaw_deg": float(yaw), "short_m": float(short), "above_m": float(above),
                              "preplace_pose": _pose(pre, r), "place_pose": _pose(ee, r),
                              "tcp": {"x": float(tcp[0]), "y": float(tcp[1]), "z": float(tcp[2])}})
                break                                # one stand-off per variant is enough
        if len(found) >= int(max_candidates):
            break
    if not found:
        raise RuntimeError(f"no reachable drop over the pad at ({pc['x']:.3f},{pc['y']:.3f}): {tried}")
    logger.info(f"{len(found)} drop candidate(s) (yaw, short, above): "
                f"{[(f['yaw_deg'], f['short_m'], f['above_m']) for f in found]}; offset {np.round(off, 4).tolist()}")
    return {"candidates": found, "place_tcp": found[0]["tcp"], "offset_xy": off.tolist()}
