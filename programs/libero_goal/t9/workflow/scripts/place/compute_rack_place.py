"""Hand poses that lay the held bottle into the rack's top tier.

The bottle is held top-down by the neck. The hand is tilted so the bottle axis rises from its base
toward the board's up-slope direction at `elevation_deg` (steeper than the board, so the hand stays
clear of the board and of the block at its top end), its base just above the board next to the
lip, with the jaws closing along the board's x axis (the bottle is symmetric about its axis, so the
yaw of the grip does not matter). Released there, the bottle tips the remaining few degrees onto
the board and rests in a groove against the lip. Poses are in the perceived board frame (lip
point, up-slope u, normal n, x axis); the hand frame sits `tcp_m` behind the jaws' grip point."""

from typing import TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation


class Output(TypedDict):
    pre_place: dict
    place: dict
    retreat: dict
    base_target: dict
    bottle_dir: dict


def _vec(d):
    return np.array([d["x"], d["y"], d["z"]], dtype=float)


def _pose(p, R):
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return {"position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])},
            "rotation": {"w": float(w), "x": float(x), "y": float(y), "z": float(z)}}


def run(ctx: NodeContext, lip_point: dict, up_slope: dict, normal: dict, x_axis: dict,
        grip_height_m: float = 0.135, elevation_deg: float = 45.0, base_clear_m: float = 0.025,
        lip_gap_m: float = 0.015, x_offset_m: float = 0.0, pre_lift_m: float = 0.06,
        retreat_m: float = 0.06, tcp_m: float = 0.10, close_sign: float = 1.0) -> Output:
    lip, u, n, xa = _vec(lip_point), _vec(up_slope), _vec(normal), _vec(x_axis)
    h = np.array([u[0], u[1], 0.0])
    h /= np.linalg.norm(h)
    e = np.radians(elevation_deg)
    a = np.cos(e) * h + np.sin(e) * np.array([0.0, 0.0, 1.0])     # bottle axis, base -> neck
    base = lip + lip_gap_m * u + base_clear_m * n + x_offset_m * xa
    grip = base + grip_height_m * a
    hand = grip + tcp_m * a
    z_ax = -a                                    # approach toward the bottle base
    x_ax = close_sign * (xa - (xa @ z_ax) * z_ax)  # jaws close along the board's x axis
    x_ax /= np.linalg.norm(x_ax)
    y_ax = np.cross(z_ax, x_ax)
    R = np.column_stack([x_ax, y_ax, z_ax])
    pre = hand + np.array([0.0, 0.0, pre_lift_m])
    ret = hand + retreat_m * a + np.array([0.0, 0.0, 0.03])
    return {"pre_place": _pose(pre, R), "place": _pose(hand, R), "retreat": _pose(ret, R),
            "base_target": {"x": float(base[0]), "y": float(base[1]), "z": float(base[2])},
            "bottle_dir": {"x": float(a[0]), "y": float(a[1]), "z": float(a[2])}}
