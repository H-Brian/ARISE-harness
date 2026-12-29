"""Choose a reachable grasp on the upright bottle's cap (grasping-direct-ik, adapted).

The bottle stands upright and its cap is the only part the short jaws can
enclose (the fingers reach ~3.5 cm behind the gripper centre, so a side grasp
of a 6 cm body closes on its near half and squeezes it away). The hand comes
from above, pitched down by ``pitch`` (90 = straight down), with the jaws
closing horizontally across the cap; the gripper centre (TCP, which sits at the
fingertips) is placed ``grasp_depth_m`` below the top of the bottle on its axis.
Hanging from its cap the bottle stays upright while carried.

As in grasping-direct-ik the hand first stops at a stand-off on the approach
line with the final rotation already applied, then moves straight in -- rotation
is never blended with the approach.

Rotation convention (measured on this hand with the head camera): end-pose +x
points out through the fingers and the jaws close along end-pose y; at the reset
pose (+x along world +y) they close along world x.

The hand keeps its grasp rotation all the way to the pad (the bottle is held
rigidly, so turning the hand would tilt it), so the rotation is chosen for both
ends: candidates (pitch x heading) are tried in order with
``robot.plan_to_pose`` (nothing moves) at the grasp stand-off, the grasp, a
stand-off ``place_above_m`` over the pad and the drop itself. The first that
plans at all four is returned; if none does, the first that plans at the grasp
end (the drop step then searches yaws about the bottle's axis on its own).
Seen in the first sweep: a top-down hand whose high drop stand-off over a far
pad did not plan came down to a low one, and the carry dragged the bottle.
"""

import logging
import math
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)

TCP_OFFSET = 0.12          # gripper centre along the end pose's +x (robot.get_tcp_pose)
SHOULDER = {0: (-0.30, -0.60), 1: (0.30, -0.60)}


class Output(TypedDict):
    arm_id: int
    pregrasp_pose: dict
    grasp_pose: dict
    grasp_tcp: dict
    approach: dict
    tried: list


def hand_rotation(heading_deg: float, pitch_deg: float) -> Rotation:
    """End-pose rotation: +x along the approach (heading in the table plane, pitched down), jaws horizontal."""
    return (Rotation.from_euler("z", heading_deg - 90.0, degrees=True)
            * Rotation.from_euler("x", -pitch_deg, degrees=True)
            * Rotation.from_euler("z", 90.0, degrees=True))


def pose_dict(p: np.ndarray, r: Rotation) -> dict:
    x, y, z, w = r.as_quat()
    return {"position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])},
            "rotation": {"w": float(w), "x": float(x), "y": float(y), "z": float(z)}}


def reachable(resp: Any) -> bool:
    if isinstance(resp, dict):
        for key in ("reachable", "success", "ok", "feasible"):
            if key in resp:
                return bool(resp[key])
    return bool(resp)


def run(ctx: NodeContext, bottle_obb: dict, arm_id: int, pad_obb: dict | None = None,
        grasp_depth_m: float = 0.02, standoff_m: float = 0.08, place_above_m: float = 0.07,
        clearance_m: float = 0.008, pitches_deg: list | None = None,
        forward_drop_y: float = 0.0, forward_pitches_deg: list | None = None) -> Output:
    c = bottle_obb["center"]
    top = float(c["z"]) + float(bottle_obb["extent"]["z"])
    target = np.array([float(c["x"]), float(c["y"]), top - float(grasp_depth_m)])
    sx, sy = SHOULDER[int(arm_id)]
    toward = math.degrees(math.atan2(target[1] - sy, target[0] - sx))
    headings = [90.0, toward, 0.5 * (toward + 90.0)]
    pitches = pitches_deg or [90.0, 75.0, 60.0]
    table = float(c["z"]) - float(bottle_obb["extent"]["z"])
    drop_tcp = None
    if pad_obb:
        pc = pad_obb["center"]
        pad_top = float(pc["z"]) + float(pad_obb["extent"]["z"])
        drop_tcp = np.array([float(pc["x"]), float(pc["y"]), pad_top + (target[2] - table) + float(clearance_m)])
        if drop_tcp[1] > float(forward_drop_y) and forward_pitches_deg:
            # far-forward drops: a vertical hand there needs the shoulder and elbow folded to their stops (the
            # drop is planned but not reached); a hand pitched toward the pad keeps the wrist lower and nearer
            pitches = list(forward_pitches_deg)

    def _plans(pose: dict) -> bool:
        try:
            return reachable(ctx.tool("robot.plan_to_pose", arm_id=int(arm_id), pose=pose))
        except Exception as exc:  # a refused plan raises
            logger.info(f"plan_to_pose raised: {exc}")
            return False

    tried, fallback = [], None
    for pitch in pitches:
        for heading in headings:
            r = hand_rotation(heading, pitch)
            d = r.apply([1.0, 0.0, 0.0])
            ee_grasp = target - TCP_OFFSET * d
            ee_pre = ee_grasp - standoff_m * d
            gp, pp = pose_dict(ee_grasp, r), pose_dict(ee_pre, r)
            ok_grasp = _plans(pp) and _plans(gp)
            ok_drop = False
            if ok_grasp and drop_tcp is not None:
                ee_drop = drop_tcp - TCP_OFFSET * d
                ok_drop = (_plans(pose_dict(ee_drop + np.array([0.0, 0.0, place_above_m]), r))
                           and _plans(pose_dict(ee_drop, r)))
            tried.append({"pitch": pitch, "heading": round(heading, 1), "grasp": ok_grasp, "drop": ok_drop})
            if not ok_grasp:
                continue
            out = {"arm_id": int(arm_id), "pregrasp_pose": pp, "grasp_pose": gp,
                   "grasp_tcp": {"x": float(target[0]), "y": float(target[1]), "z": float(target[2])},
                   "approach": {"heading_deg": float(heading), "pitch_deg": float(pitch)}, "tried": tried}
            if ok_drop or drop_tcp is None:
                logger.info(f"grasp pitch {pitch} heading {heading:.1f} tcp {np.round(target, 3).tolist()} "
                            f"(drop reachable too) after {len(tried)} candidate(s)")
                return out
            fallback = fallback or out
    if fallback is not None:
        logger.info(f"no rotation reaches both ends; grasp pitch {fallback['approach']['pitch_deg']} heading "
                    f"{fallback['approach']['heading_deg']:.1f} (grasp end only); tried {tried}")
        return fallback
    raise RuntimeError(f"no reachable cap grasp for bottle at ({target[0]:.3f},{target[1]:.3f},"
                       f"{target[2]:.3f}) with arm {arm_id}: {tried}")
