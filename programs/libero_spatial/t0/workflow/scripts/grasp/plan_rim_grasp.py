"""Plan a top-down rim grasp on the perceived bowl, and the hand-to-bowl offset
the place step needs.

The fingers straddle the bowl wall just below the rim and close radially. Every
side of the rim (10 deg steps) is scored on
  * room for the outer finger: distance to anything else standing on the table
    (perceived obstacle points) taller than the finger bottom;
  * reach: the hand at the grasp and at the place pose over the plate stays inside
    the arm's comfortable radius (a far plate is placed with the hand on the near side);
  * for a tilted bowl (rim plane not level): the high side of the rim, where the
    wall is closest to vertical and the fingers stay above whatever the bowl leans on;
  * a small preference for the smallest wrist turn.
Heights are relative to the perceived table plane. The bowl's bottom centre is
recovered from the rim plane (bowl axis = rim normal, rim 51 mm above the bottom),
so a tilted bowl is placed by where its bottom is, not by its rim centre.
"""
import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)

RIM_R = 0.048          # wall radius just below the rim (outer rim ~53 mm)
BELOW_RIM = 0.022      # pad centre depth below the rim top
FINGER_OPEN = 0.040    # each finger sits ~4 cm from the TCP when open
TCP_TO_PAD = 0.105     # the public TCP sits this far above the finger pads (measured in the wrist
                       # camera: fingertips 0.116 m below the TCP with the hand pointing down)
BOWL_H = 0.051         # rim height above the bowl bottom
FOOT_R = 0.027         # bottom ring radius (lowest point of a tilted bowl)
INV_BELOW_TOP = 0.011  # upside-down bowl: pad centre this far below the top of the dome (the foot)
HOLD_R = 0.045         # effective bowl-centre distance from the pads once the jaws have closed
                       # (measured from released bowls once the carry is speed-limited)
UNTILT_MAX_DEG = 35.0  # transport stands a tilted bowl up by turning the hand about the pads (plan_place)
REACH_PLACE = 0.75     # comfortable TCP radius from the arm column, hand pointing down
REACH_GRASP = 0.78
REACH_PLACE_TILTED = 0.73   # leave room for the hand to swing out while it stands the bowl up


def _pose(p, R) -> dict:
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return {"position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])},
            "rotation": {"x": float(x), "y": float(y), "z": float(z), "w": float(w)}}


def _rot_close(c: np.ndarray) -> np.ndarray:
    """Top-down TCP rotation whose local x (the jaw closing axis) is c."""
    c = np.array([c[0], c[1], 0.0]) / np.linalg.norm(c[:2])
    return np.column_stack([c, [c[1], -c[0], 0.0], [0.0, 0.0, -1.0]])


class Output(TypedDict):
    pregrasp_pose: dict
    grasp_pose: dict
    lift_pose: dict
    grasp_offset_xy: dict
    tcp_above_bowl_bottom: float
    pad_to_bottom: dict
    bowl_axis: dict
    clearance_m: float
    heading_deg: float


def run(ctx: NodeContext, target_xy: dict, table_z: float, obstacles: dict, ee_pose: dict,
        rim_plane: dict, plate_xy: dict, min_pad_h: float = 0.0, inverted: bool = False, lift_clear_m: float = 0.12, pre_clear_m: float = 0.06,
        lift_away_m: float = 0.05) -> Output:
    ctr = np.array([target_xy["x"], target_xy["y"]], dtype=float)
    plate = np.array([plate_xy["x"], plate_xy["y"]], dtype=float)
    c0, gx, gy = float(rim_plane["x"]), float(rim_plane["y"]), float(rim_plane["z"])
    n = np.array([-gx, -gy, 1.0]) / np.linalg.norm([gx, gy, 1.0])
    tilt = float(np.degrees(np.arccos(n[2])))
    bottom = np.array([ctr[0], ctr[1], c0]) - BOWL_H * n        # (x, y, height above table)
    low_below_bottom = FOOT_R * float(np.sqrt(max(0.0, 1.0 - n[2] ** 2)))
    obs = np.asarray((obstacles or {}).get("points", []), dtype=float).reshape(-1, 3)
    if inverted:
        # upside-down bowl: pinch across the dome just below its foot, jaws centred on the bowl
        n = np.array([0.0, 0.0, 1.0])
        tilt = 0.0
        bottom = np.array([ctr[0], ctr[1], 0.0])          # lowest point: the rim resting on the table
        low_below_bottom = 0.0
    q = ee_pose["rotation"]
    c_now = Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()[:, 0]
    best = None
    for deg in range(0, 360, 10):
        phi = np.radians(deg)
        d = np.array([np.cos(phi), np.sin(phi)])
        slope = 0.0 if inverted else gx * d[0] + gy * d[1]
        local = c0 + RIM_R * slope
        pad_h = local - BELOW_RIM
        if inverted:
            pad_h = c0 - INV_BELOW_TOP
        nest_pen = 0.0
        if min_pad_h > 0.0:
            pad_h = max(pad_h, min(float(min_pad_h), local - 0.009))
            nest_pen = 5.0 * max(0.0, float(min_pad_h) + 0.009 - local)
        r_h = 0.0 if inverted else RIM_R / np.sqrt(1.0 + slope ** 2)
        g = ctr + d * r_h
        tall = obs[obs[:, 2] > pad_h - 0.015][:, :2] if len(obs) else np.zeros((0, 2))
        samples = [ctr + d * (r_h + FINGER_OPEN + s) for s in (-0.012, 0.0, 0.012)]
        if inverted:
            samples += [ctr - d * (FINGER_OPEN + s) for s in (-0.012, 0.0, 0.012)]
        samples += [ctr + d * (r_h + FINGER_OPEN) + np.array([-d[1], d[0]]) * s for s in (-0.012, 0.012)]
        clear = min(float(np.min(np.linalg.norm(tall - s, axis=1))) for s in samples) if len(tall) else 1.0
        off = g - bottom[:2]
        shift = TCP_TO_PAD * np.sin(np.radians(min(tilt, UNTILT_MAX_DEG))) if tilt > 5.0 else 0.0
        r_place = float(np.linalg.norm(plate + off + shift * d))
        r_grasp = float(np.linalg.norm(g))
        turn = float(np.degrees(np.arccos(min(1.0, abs(float(d @ c_now[:2]))))))
        score = (min(clear, 0.05) - 0.0001 * turn - 3.0 * max(0.0, r_place - (REACH_PLACE_TILTED if tilt > 5.0 else REACH_PLACE)) - max(0.0, r_grasp - REACH_GRASP)
                 + (2.0 * (local - c0) if tilt > 8.0 else 0.0) - nest_pen
                 - (1.0 if clear < 0.03 else 0.0))   # an outer finger this close catches the neighbour
        if best is None or score > best[0]:
            best = (score, deg, d, clear, turn, g, pad_h, local, off, r_place)
    _, deg, d, clear, turn, g, pad_h, local, off, r_place = best
    # the jaws are symmetric, so c and -c grasp alike; pick the one whose wrist turn keeps joint 7
    # inside its travel (from the reset posture it has ~120 deg of room counter-clockwise, little clockwise)
    yaw_now = np.degrees(np.arctan2(c_now[1], c_now[0]))
    delta = (np.degrees(np.arctan2(d[1], d[0])) - yaw_now + 180.0) % 360.0 - 180.0
    c = d if -60.0 <= delta <= 120.0 else -d
    R = _rot_close(c)
    tz = float(table_z)
    tcp_h = pad_h + TCP_TO_PAD
    grasp = np.array([g[0], g[1], tz + tcp_h])
    pre = grasp + np.array([0, 0, BELOW_RIM + pre_clear_m])
    lift = grasp + np.array([0, 0, lift_clear_m])
    away = bottom[:2] - plate
    if tilt > 10.0 and np.linalg.norm(away) < 0.12:
        # a bowl leaning on the plate can hook the plate rim with its low rim: back away from the plate as it rises
        lift[:2] += lift_away_m * away / max(np.linalg.norm(away), 1e-9)
    out = {
        "pregrasp_pose": _pose(pre, R), "grasp_pose": _pose(grasp, R), "lift_pose": _pose(lift, R),
        "grasp_offset_xy": {"x": float(off[0]), "y": float(off[1]), "z": 0.0},
        # TCP height above the lowest point of the held bowl
        "tcp_above_bowl_bottom": float(tcp_h - bottom[2] + low_below_bottom),
        "clearance_m": float(clear), "heading_deg": float(deg),
        # world vector from the finger pads to the bowl's bottom centre at the grasp, and the bowl axis
        "pad_to_bottom": ({"x": 0.0, "y": 0.0, "z": float(-pad_h)} if inverted else
                          {"x": float(bottom[0] - g[0] + d[0] * (RIM_R - HOLD_R)),
                           "y": float(bottom[1] - g[1] + d[1] * (RIM_R - HOLD_R)), "z": float(bottom[2] - pad_h)}),
        "bowl_axis": {"x": float(n[0]), "y": float(n[1]), "z": float(n[2])},
    }
    log.info("rim_grasp", extra={"data": {"heading_deg": deg, "clearance_m": float(clear), "turn_deg": turn,
                                          "grasp": grasp.tolist(), "tilt_deg": tilt, "local_rim_h": float(local),
                                          "pad_h": float(pad_h), "bottom": bottom.tolist(), "r_place": r_place}})
    return out
