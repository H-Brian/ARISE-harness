"""Plan an inside-the-rim drag of the plate onto the goal (two legs).

The plate is boxed in: the cabinet stands ~4 cm from its -y edge (no room for
the hand behind it), the bowl is beside its -x edge and its +x side is at the
arm's reach limit. Its rim is ten slabs tilted only ~20 deg, so everything is
done from INSIDE the plate, fingertips 2 mm above its floor (below the crest):

- leg A (+y, away from the bowl and the cabinet): closed fingertips carried
  across; the plate trails them by LAG_A.
- recenter: fingertips back to the plate centre (moving inwards does not move
  the plate), jaws opened part way so the two fingertips stand +-3 cm apart
  across the travel direction.
- leg B (towards the goal, mainly -x): the two fingertips cradle the inner rim
  at two points (a single point lets the disc slide off sideways), moved in
  short sub-steps (a saturated servo move makes the fingertips hop the 20-deg
  rim). The plate trails the fingertip pair by LAG_B.

Each leg is driven with the jaw closing axis perpendicular to its travel, so
the fingertips lead with their flat sides (the tapered outer finger face wedges
up the rim). Between the legs the hand rises just above the rim crest, returns
over the plate centre and turns there (turning inside the plate stalls).
"""
from typing import Any, TypedDict
import logging
import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)

EE_TO_TIP = 0.1143     # reported TCP pose -> bottom of the closed fingertips (stall measured on the plate floor)
FLOOR_H = 0.0068       # plate floor top above the table


class Output(TypedDict):
    route: str
    a_hover: dict
    a_down: dict
    a_press: dict
    a_drag: dict
    turn: dict
    b_down: dict
    b_steps: list
    b_up: dict
    waypoint: list
    legs: list


def _pose(p, z, rot):
    return {"position": {"x": float(p[0]), "y": float(p[1]), "z": float(z)}, "rotation": dict(rot)}


def _yawed(rot: dict, d) -> dict:
    """Hand turned about world z so the gripper close axis (local y) is perpendicular to d."""
    r0 = Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]])
    c = r0.apply([0.0, 1.0, 0.0])
    want = np.array([-d[1], d[0]])
    a = float(np.arctan2(c[0] * want[1] - c[1] * want[0], c[0] * want[0] + c[1] * want[1]))
    if a > np.pi / 2:
        a -= np.pi
    elif a < -np.pi / 2:
        a += np.pi
    q = (Rotation.from_euler("z", a) * r0).as_quat()
    return {"x": float(q[0]), "y": float(q[1]), "z": float(q[2]), "w": float(q[3])}


def run(ctx: NodeContext, home_rotation: Any = None, plate_center: Any = None, target_xy: Any = None,
        table_z: float = -0.012, lag_a_m: float = 0.035, lag_b_m: float = 0.041,
        tip_above_floor_m: float = 0.002, hover_h_m: float = 0.06, b_substeps: int = 8,
        min_leg_m: float = 0.004, turn_h_m: float = 0.035, mode: str = "cradle",
        b_tip_above_floor_m: float | None = None, yaw_deg: float = 45.0,
        bowl_found: bool = False, bowl_center: Any = None, bowl_clear_m: float = 0.135,
        max_shift_m: float = 0.015, down_tip_above_floor_m: float = 0.002,
        press_tip_above_floor_m: float = 0.002) -> Output:
    p0 = np.array(plate_center, dtype=float)
    t = np.array(target_xy, dtype=float)
    w = np.array([p0[0], t[1]])                       # end of leg A
    z = lambda h: table_z + h + EE_TO_TIP
    dz = z(FLOOR_H + tip_above_floor_m)
    la = float(w[1] - p0[1])
    da = np.array([0.0, 1.0 if la >= 0 else -1.0])
    lb_vec = t - w
    lb = float(np.linalg.norm(lb_vec))
    db = lb_vec / lb if lb > 1e-6 else np.array([-1.0, 0.0])
    rot_a = _yawed(home_rotation, da)
    rot = _yawed(home_rotation, db)
    if mode != "cradle":
        # one fixed yaw for both legs: closing axis at yaw_deg from the home axis, so leg A (+y) and
        # leg B (-x) present the same fingertip corner to the rim and no turn is needed
        r0 = Rotation.from_quat([home_rotation["x"], home_rotation["y"], home_rotation["z"], home_rotation["w"]])
        q = (Rotation.from_euler("z", np.radians(yaw_deg)) * r0).as_quat()
        rot_a = rot = {"x": float(q[0]), "y": float(q[1]), "z": float(q[2]), "w": float(q[3])}
        if lag_b_m == 0.041:
            lag_b_m = lag_a_m
    dzb = z(FLOOR_H + (tip_above_floor_m if b_tip_above_floor_m is None else b_tip_above_floor_m))
    # the gripper housing (wider than the fingertips) can touch the bowl rim when the plate starts
    # right beside the bowl: come down off-centre, away from the bowl, by up to max_shift_m
    shift = np.zeros(2)
    if bowl_found and bowl_center is not None:
        v = p0 - np.array(bowl_center, dtype=float)
        dist = float(np.linalg.norm(v))
        if 1e-6 < dist < bowl_clear_m:
            shift = v / dist * min(max_shift_m, bowl_clear_m - dist)
    p_in = p0 + shift
    a_end = (w + shift + lag_a_m * da) if abs(la) > min_leg_m else p_in
    b_end = t + lag_b_m * db
    k = max(1, int(b_substeps))
    b_steps = [_pose(w + (b_end - w) * (i + 1) / k, dzb, rot) for i in range(k)]
    out: Output = {
        "route": "planned",
        "a_hover": _pose(p_in, z(hover_h_m), rot_a),
        "a_down": _pose(p_in, z(FLOOR_H + down_tip_above_floor_m), rot_a),   # reachable without contact; legs press
        "a_press": _pose(p_in, z(FLOOR_H + press_tip_above_floor_m), rot_a),
        "a_drag": _pose(a_end, dz, rot_a),
        "turn": _pose(w, z(turn_h_m), rot),
        "b_down": _pose(w, dzb, rot),
        "b_steps": b_steps,
        "b_up": _pose(b_end, z(hover_h_m), rot),
        "waypoint": [float(w[0]), float(w[1])],
        "legs": [la, lb],
    }
    log.info("drag_plan", extra={"data": {"p0": p0.tolist(), "w": w.tolist(), "t": t.tolist(), "legs": [la, lb]}})
    return out
