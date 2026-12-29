"""Move the fingertip centre (TCP) to a pose (IK servo or a straight Cartesian line) and check arrival.

robot.get_ee_pose / go_to_pose address the hand link; the fingertip centre sits
`tcp_offset_m` further along the tool's approach axis (+z of the hand frame),
measured once from the start observation (hand link vs. the public TCP
position: 0.107 m). Poses passed here are fingertip-centre poses.
"""
import logging
import math
from typing import Any, TypedDict

import numpy as np
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)


class Output(TypedDict):
    reached: dict
    error_m: float


def _axis_z(rot: dict) -> np.ndarray:
    return Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]]).as_matrix()[:, 2]


def run(ctx: Any, pose: dict, cartesian: bool = False, max_steps: int = 0, tol_m: float = 0.02,
        z_offset: float = 0.0, tcp_offset_m: float = 0.107) -> Output:
    rot = dict(pose["rotation"])
    tcp = np.array([float(pose["position"][k]) for k in "xyz"])
    tcp[2] += float(z_offset)
    hand = tcp - tcp_offset_m * _axis_z(rot)
    target = {"position": {"x": float(hand[0]), "y": float(hand[1]), "z": float(hand[2])}, "rotation": rot}
    stalled = ""
    try:
        if cartesian:
            ctx.tool("robot.go_to_pose_cartesian", pose=target)
        else:
            kw = {"max_steps": int(max_steps)} if max_steps else {}
            ctx.tool("robot.go_to_pose", pose=target, **kw)
    except Exception as exc:  # noqa: BLE001 - a stall short of the pose is judged by the reading below
        stalled = str(exc)[:300]
    got = ctx.tool("robot.get_ee_pose")["pose"]
    got_tcp = np.array([got["position"][k] for k in "xyz"]) + tcp_offset_m * _axis_z(got["rotation"])
    err = float(np.linalg.norm(got_tcp - tcp))
    logger.info("move", extra={"data": {"err_m": err, "tcp": [round(float(v), 4) for v in got_tcp],
                                        "stalled": stalled}})
    if err > tol_m:
        raise RuntimeError(f"move missed its TCP pose by {err:.3f} m (tol {tol_m}); "
                           f"target={np.round(tcp, 3).tolist()} got={np.round(got_tcp, 3).tolist()}")
    return {"reached": {"x": float(got_tcp[0]), "y": float(got_tcp[1]), "z": float(got_tcp[2])}, "error_m": err}
