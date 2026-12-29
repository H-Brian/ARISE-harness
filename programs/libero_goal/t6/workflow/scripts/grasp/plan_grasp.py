"""Top-down grasp of the perceived cream-cheese box, closing across its short axis.

Adapted from grasping-direct-ik's refine_top_down_grasp: the rotation comes from
robot.grasp_frame (the hand's own approach/close axes) with the close heading on
the OBB's shorter horizontal axis. A parallel jaw closes identically at heading
h and h+180 deg, so of the two the one nearest the hand's current rotation is
kept that leaves joint 7 nearest the middle of its travel - the wrist can turn
90 deg either way, and one way runs joint 7 into its stop.
The TCP height is the box's support plane plus `grasp_height_m` (the pads close
on the box's lower-middle, the fingertips stay off the table).
"""
import logging
from typing import Any, TypedDict

import numpy as np
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)


class Output(TypedDict):
    grasp_pose: dict
    close_heading_deg: float
    box_height_m: float
    jaw_width_m: float


def _quat(r: dict) -> Rotation:
    return Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]])


def _close_heading(rot: Rotation) -> float:
    y = rot.as_matrix()[:, 1]
    return float(np.arctan2(y[1], y[0]))


def run(ctx: Any, target_obb: dict, grasp_height_m: float = 0.011, max_grasp_frac: float = 0.55,
        close_twist_deg: float = 90.0) -> Output:
    """``close_twist_deg``: the jaws of this hand actually close 90 deg from the
    close axis robot.grasp_frame reports (measured: at the start pose the wrist
    camera shows the fingers opening across world y while grasp_frame's close
    axis maps to world x, and a grasp commanded at heading -90 closed along x).
    The commanded heading is the wanted jaw heading minus this twist."""
    q = target_obb["orientation"]
    R = Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()
    ext = np.array([target_obb["extent"][k] for k in ("x", "y", "z")], dtype=float)
    vertical = int(np.argmax(np.abs(R.T @ np.array([0.0, 0.0, 1.0]))))
    horizontal = [i for i in range(3) if i != vertical]
    short = min(horizontal, key=lambda i: ext[i])
    axis = R[:, short].copy()
    axis[2] = 0.0
    axis /= max(np.linalg.norm(axis), 1e-9)
    heading = float(np.degrees(np.arctan2(axis[1], axis[0]))) - float(close_twist_deg)
    c = target_obb["center"]
    height = 2.0 * float(ext[vertical])
    base_z = float(c["z"]) - float(ext[vertical])
    z = base_z + min(grasp_height_m, max_grasp_frac * height + 0.002)
    current = _quat(ctx.tool("robot.get_ee_pose")["pose"]["rotation"])
    q7_now = float(ctx.tool("robot.get_observation")["arms"][0]["joint_state"]["positions"][6])
    best = None
    scores = []
    for h in (heading, heading + 180.0):
        h = (h + 180.0) % 360.0 - 180.0
        gf = ctx.tool("robot.grasp_frame", approach={"x": 0.0, "y": 0.0, "z": -1.0}, close_heading_deg=h)
        ang = float((current.inv() * _quat(gf["rotation"])).magnitude())
        # With the tool pointing down, joint 7 turns the hand about world -z:
        # a yaw of +d about world z costs joint 7 a change of -d.
        d = _close_heading(_quat(gf["rotation"])) - _close_heading(current)
        d = (d + np.pi) % (2.0 * np.pi) - np.pi
        q7 = q7_now - d
        score = -abs(q7)
        scores.append((h, q7, ang))
        if best is None or score > best[3]:
            best = (ang, h, gf["rotation"], score)
    logger.info("headings", extra={"data": {"scores": scores}})
    pose = {"position": {"x": float(c["x"]), "y": float(c["y"]), "z": float(z)},
            "rotation": {k: float(v) for k, v in best[2].items()}}
    logger.info("grasp", extra={"data": {"heading": best[1], "turn_deg": float(np.degrees(best[0])),
                                         "z": z, "box_h": height}})
    across = 2.0 * float(ext[short])
    return {"grasp_pose": pose, "close_heading_deg": best[1], "box_height_m": height, "jaw_width_m": across}
