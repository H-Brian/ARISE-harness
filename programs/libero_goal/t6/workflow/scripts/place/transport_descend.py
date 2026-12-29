"""Carry the held box over the perceived bowl and lower it to just above the rim (release is place_release).

Adapted from transporting-objects' transport_descend_linear (walled-container
fast path): heights are derived from the perceived bowl (its rim = OBB top), the
lateral leg runs at a carry height that clears the rim plus the hanging box, the
descent is a straight vertical line.
"""
import logging
import math

import numpy as np
from scipy.spatial.transform import Rotation
from typing import Any, TypedDict

logger = logging.getLogger(__name__)


class Output(TypedDict):
    place_position: dict
    route: str


TCP_OFFSET_M = 0.107  # hand link -> fingertip centre along the tool's approach axis (measured)


def _axis_z(rot: dict) -> np.ndarray:
    return Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]]).as_matrix()[:, 2]


def _cart(ctx: Any, x: float, y: float, z: float, rot: dict, tol: float = 0.03) -> dict:
    """Straight line taking the fingertip centre to (x, y, z); returns the hand pose commanded."""
    hand = np.array([x, y, z]) - TCP_OFFSET_M * _axis_z(rot)
    ctx.tool("robot.go_to_pose_cartesian",
             pose={"position": {"x": float(hand[0]), "y": float(hand[1]), "z": float(hand[2])}, "rotation": rot})
    got = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    err = math.dist([got["x"], got["y"], got["z"]], hand.tolist())
    if err > tol:
        raise RuntimeError(f"transport leg to TCP ({x:.3f},{y:.3f},{z:.3f}) missed by {err:.3f} m")
    return {"x": float(hand[0]), "y": float(hand[1]), "z": float(hand[2])}


def run(ctx: Any, bowl_obb: dict, carry_clearance_m: float = 0.07, release_above_rim_m: float = 0.02,
        offset_x: float = 0.0, offset_y: float = 0.0) -> Output:
    c, e = bowl_obb["center"], bowl_obb["extent"]
    rim_z = float(c["z"]) + float(e["z"])
    bx, by = float(c["x"]) + offset_x, float(c["y"]) + offset_y
    pose = ctx.tool("robot.get_ee_pose")["pose"]
    rot = pose["rotation"]
    tcp_z = float(pose["position"]["z"]) + TCP_OFFSET_M * float(_axis_z(rot)[2])
    carry_z = max(tcp_z, rim_z + carry_clearance_m)
    _cart(ctx, bx, by, carry_z, rot)
    release_z = rim_z + release_above_rim_m
    hand = _cart(ctx, bx, by, release_z, rot)
    logger.info("place", extra={"data": {"rim_z": rim_z, "release_z": release_z, "x": bx, "y": by}})
    # place_position is the HAND pose at release (place_release rises from it).
    return {"place_position": hand, "route": "placed"}
