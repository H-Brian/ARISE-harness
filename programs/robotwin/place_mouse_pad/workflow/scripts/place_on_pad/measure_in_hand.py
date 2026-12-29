"""Where the mouse sits in the hand, from the front camera, and the release poses that follow.

The jaws centre the mouse across its width, but along its length it can sit
off the gripper centre: the perceived centre is a few mm off, and closing on
a tapered body pushes it along its axis (up to ~3 cm seen). Held with its
long axis along world x in front of the front camera, both ends of the mouse
are in view; the depth points in a box under the hand give its two ends and
its underside. The offset of its middle from the gripper centre, along the
hand's own z axis, is carried into the place orientation (psi 0 or 180, the
jaws along world x, so the mouse lies along the pad), and the gripper centre
is driven to pad centre minus that offset. The release height comes from the
measured underside.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)
TCP_OFFSET = 0.12


class Output(TypedDict):
    offset_m: float
    bottom_below_tcp_m: float
    measured_length_m: float
    psi_place: float
    carry_pose: dict
    place_pose: dict
    retract_pose: dict
    evidence: str


def _mat(pose: dict) -> np.ndarray:
    r, p = pose["rotation"], pose["position"]
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix()
    m[:3, 3] = [p["x"], p["y"], p["z"]]
    return m


def _rot(psi_deg: float) -> np.ndarray:
    p = np.radians(psi_deg)
    x = np.array([0.0, 0.0, -1.0])
    y = np.array([np.cos(p), np.sin(p), 0.0])
    return np.column_stack([x, y, np.cross(x, y)])


def _pose(tcp: np.ndarray, psi: float) -> dict:
    R = _rot(psi)
    e = tcp - TCP_OFFSET * R[:, 0]
    q = Rotation.from_matrix(R).as_quat()
    return {"position": {"x": float(e[0]), "y": float(e[1]), "z": float(e[2])},
            "rotation": {"w": float(q[3]), "x": float(q[0]), "y": float(q[1]), "z": float(q[2])}}


def _points(frame: dict) -> np.ndarray:
    depth = np.asarray(frame["depth"], dtype=np.float64)
    k = np.asarray(frame["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    ok = np.isfinite(depth) & (depth > 0)
    z = depth[ok]
    cam = np.stack([(us[ok] - k[0, 2]) * z / k[0, 0], (vs[ok] - k[1, 2]) * z / k[1, 1], z], axis=-1)
    m = _mat(frame["pose"])
    return cam @ m[:3, :3].T + m[:3, 3]


def run(
    ctx: NodeContext,
    observation: Any = None,
    arm_id: int = 1,
    camera_name: str = "front_camera",
    psi_measure: float = 90.0,
    pad_center: Any = None,
    length_m: float = 0.1,
    tcp_dz: float = 0.02,
    release_gap_m: float = 0.008,
    carry_dz: float = 0.08,
    retract_dz: float = 0.08,
    box_half_y_m: float = 0.07,
    box_below_m: float = 0.09,
    box_above_m: float = 0.008,
    min_points: int = 80,
    max_offset_m: float = 0.04,
) -> Output:
    arm = observation["arms"][arm_id]
    T_ee = _mat(arm["ee_pose"])
    tcp = T_ee[:3, 3] + TCP_OFFSET * T_ee[:3, 0]
    frame = next(f for f in observation["cameras"] if f["name"] == camera_name)
    pts = _points(frame)
    half_x = 0.5 * length_m + 0.04
    sel = ((np.abs(pts[:, 0] - tcp[0]) < half_x) & (np.abs(pts[:, 1] - tcp[1]) < box_half_y_m)
           & (pts[:, 2] > tcp[2] - box_below_m) & (pts[:, 2] < tcp[2] + box_above_m))
    p = pts[sel]
    notes = []
    offset, bottom, meas_len = 0.0, tcp_dz, 0.0
    if len(p) >= min_points:
        x_lo, x_hi = np.percentile(p[:, 0], [0.5, 99.5])
        meas_len = float(x_hi - x_lo)
        z_lo = float(np.percentile(p[:, 2], 0.5))
        z_axis = _rot(psi_measure)[:, 2]            # the hand's z axis, along world +-x here
        off = (0.5 * (x_lo + x_hi) - tcp[0]) * float(z_axis[0])
        if 0.6 * length_m <= meas_len <= 1.6 * length_m + 0.02 and abs(off) <= max_offset_m:
            offset = float(off)
            bottom = float(np.clip(tcp[2] - z_lo, 0.0, 0.08))
        else:
            notes.append(f"implausible in-hand reading (length {1000 * meas_len:.0f} mm vs {1000 * length_m:.0f}, "
                         f"offset {1000 * off:.0f} mm); kept the grasp's own offsets")
    else:
        notes.append(f"only {len(p)} points under the hand; kept the grasp's own offsets")
    pad = np.array([pad_center["x"], pad_center["y"], pad_center["z"]], dtype=np.float64)
    z_rel = pad[2] + bottom + release_gap_m
    tried = []
    for psi_place in (0.0, 180.0):
        z_axis_place = _rot(psi_place)[:, 2]
        target = pad - offset * z_axis_place
        place_tcp = np.array([target[0], target[1], z_rel])
        try:
            ok = bool(ctx.tool("robot.plan_to_pose", arm_id=arm_id,
                               pose=_pose(place_tcp + [0.0, 0.0, carry_dz], psi_place)).get("reachable"))
        except Exception as e:  # noqa: BLE001
            ok = False
        tried.append(psi_place)
        if ok:
            break
    else:
        psi_place = 0.0
        target = pad - offset * _rot(psi_place)[:, 2]
        place_tcp = np.array([target[0], target[1], z_rel])
        notes.append("planner refused both place headings; trying psi 0 anyway")
    ev = (f"in hand: {len(p)} pts, length {1000 * meas_len:.0f} mm, centre {1000 * offset:+.1f} mm along hand z, "
          f"underside {1000 * bottom:.0f} mm below tcp; release tcp at ({target[0]:.4f}, {target[1]:.4f}, {z_rel:.4f})"
          + ("; " + "; ".join(notes) if notes else ""))
    logger.info("in_hand", extra={"data": {"n": int(len(p)), "offset": offset, "bottom": bottom, "len": meas_len,
                                           "tcp": tcp.tolist(), "notes": notes}})
    return {"offset_m": offset, "bottom_below_tcp_m": bottom, "measured_length_m": meas_len, "psi_place": psi_place,
            "carry_pose": _pose(place_tcp + [0.0, 0.0, carry_dz], psi_place),
            "place_pose": _pose(place_tcp, psi_place),
            "retract_pose": _pose(place_tcp + [0.0, 0.0, retract_dz], psi_place),
            "evidence": ev}
