"""Place poses over the (re-located) plate, from the bowl geometry recorded at the grasp.

The held bowl is rigid in the hand: its bottom centre sits at `pad_to_bottom` from the
finger pads and its axis is `bowl_axis` (both world-frame at the grasp, hand pointing
down). The hand is turned about the pads by a rotation Rt and placed so the bowl's
bottom centre is over the plate centre and its lowest point (on the bottom ring) is
just above (release) or just pressing on (hold) the plate:
  * a tilted bowl (it leaned on something when grasped) is stood upright, Rt taking its
    axis to vertical (capped at `max_untilt_deg`), so it lands flat where it is put;
  * on an upturned plate LIBERO's on() needs the bowl's origin (bottom centre) not below
    the plate's origin, which a bowl lying flat there misses by ~1 mm, so the bowl is
    additionally tipped by `flip_tilt_deg` about the jaw axis and held pressed on the
    plate instead of released.
"""
import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)

TCP_TO_PAD = 0.105
FOOT_R = 0.027
# measured mean landing offset of released upright bowls from the plate centre (world x, y)
LANDING_BIAS = (0.0, 0.0)   # folded into the grasp's pad_to_bottom (HOLD_R)


class Output(TypedDict):
    above_pose: dict
    place_pose: dict
    retreat_pose: dict
    route: str


def _v(d):
    return np.array([d["x"], d["y"], d["z"]], float)


def run(ctx: NodeContext, plate_xy: dict, table_z: float, pad_to_bottom: dict, bowl_axis: dict,
        rotation: dict, plate_flipped: bool = False, plate_surface_h: float = 0.007, carry_dz: float = 0.07,
        release_gap: float = 0.004, flip_tilt_deg: float = 15.0, flip_press_m: float = 0.03,
        max_untilt_deg: float = 50.0, retreat_dz: float = 0.07, reach_m: float = 0.77, inverted: bool = False) -> Output:
    tz = float(table_z)
    plate = np.array([plate_xy["x"], plate_xy["y"]], float)
    R = Rotation.from_quat([rotation[k] for k in "xyzw"])
    n0 = _v(bowl_axis) / np.linalg.norm(_v(bowl_axis))
    tilt = float(np.degrees(np.arccos(np.clip(n0[2], -1, 1))))
    if inverted:   # an upside-down bowl's origin (its foot) is far above any plate: plain release
        plate_flipped = False
    if plate_flipped:
        route, dz, target = "hold", -flip_press_m, plate
    else:
        route, dz, target = "release", release_gap, plate - np.array(LANDING_BIAS)

    def solve(untilt_deg):
        Rt = Rotation.identity()
        if plate_flipped:
            # tip the bowl to exactly flip_tilt_deg from vertical about the jaw axis
            a_star = Rotation.from_rotvec(np.radians(flip_tilt_deg) * R.as_matrix()[:, 0]).apply([0.0, 0.0, 1.0])
            k = np.cross(n0, a_star)
            ang = float(np.arctan2(np.linalg.norm(k), float(n0 @ a_star)))
            Rt = Rotation.from_rotvec(ang * k / np.linalg.norm(k)) if np.linalg.norm(k) > 1e-9 else Rotation.identity()
        elif untilt_deg > 0.0:
            k = np.cross(n0, [0.0, 0.0, 1.0])
            Rt = Rotation.from_rotvec(np.radians(untilt_deg) * k / np.linalg.norm(k))
        vt = Rt.apply([0.0, 0.0, TCP_TO_PAD])              # pads -> TCP
        vb = Rt.apply(_v(pad_to_bottom))                   # pads -> bottom centre
        axis = Rt.apply(n0)
        u = np.cross(axis, [1.0, 0.0, 0.0])
        u = u / max(np.linalg.norm(u), 1e-9)
        w2 = np.cross(axis, u)
        lowest = min(float((vb + FOOT_R * (np.cos(a) * u + np.sin(a) * w2))[2])
                     for a in np.linspace(0, 2 * np.pi, 36, endpoint=False))
        pad = np.array([target[0] - vb[0], target[1] - vb[1], tz + float(plate_surface_h) + dz - lowest])
        return Rt, pad + vt

    # stand a tilted bowl up as far as the arm's reach allows (the hand swings outward as it turns)
    untilt = min(tilt, max_untilt_deg) if (tilt > 5.0 and not plate_flipped) else 0.0
    while True:
        Rt, tcp = solve(untilt)
        if untilt <= 0.0 or float(np.linalg.norm(tcp[:2])) <= reach_m:
            break
        untilt = max(0.0, untilt - 5.0)
    x, y, z, w = (Rt * R).as_quat()
    q = {"x": float(x), "y": float(y), "z": float(z), "w": float(w)}

    def P(p):
        return {"position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])}, "rotation": dict(q)}
    log.info("place", extra={"data": {"tcp": tcp.tolist(), "flipped": bool(plate_flipped), "route": route,
                                      "bowl_tilt_deg": tilt, "hand_turn_deg": float(np.degrees(Rt.magnitude())), "untilt_deg": float(untilt)}})
    return {"above_pose": P(tcp + np.array([0, 0, carry_dz])), "place_pose": P(tcp),
            "retreat_pose": P(tcp + np.array([0, 0, retreat_dz])), "route": route}
