"""Plan a top-down rim pinch on a bowl (adapted grasping-direct-ik refine/align).

The bowl is wider than the jaw span, so the jaws straddle the wall: the TCP is
placed on the rim circle at ``rim_radius`` from the perceived centre, the
closing axis radial. The side is chosen among 12 headings: it must keep the
outer finger clear of every other perceived object, and prefers the side that
faces the robot and needs the least wrist yaw from the start posture. The
rotation comes from robot.grasp_frame (this hand's closing axis), the hover is
straight above the grasp with the same rotation (align-then-descend).
"""
import logging
from typing import TypedDict

import numpy as np
from scipy.spatial.transform import Rotation
from gap import NodeContext

log = logging.getLogger(__name__)


JAW_YAW_FIX_DEG = 90.0


class Output(TypedDict):
    grasp_pose: dict
    hover_pose: dict
    grasp_offset: dict
    heading_deg: float
    grasp_z: float
    descend_leg: str


def run(ctx: NodeContext, bowl_obb: dict, obstacles: dict, table_z: float, bowl_cloud: dict | None = None,
        plate_obb: dict | None = None, carry_weight: float = 1.0,
        rim_radius: float = 0.046, rim_height: float = 0.052, pinch_depth: float = 0.020,
        grip_depth: float = 0.107, tilt_radius: float = 0.80, tilt_deg: float = 25.0, hover_dz: float = 0.07, clearance: float = 0.03) -> Output:
    c = np.array([bowl_obb["center"]["x"], bowl_obb["center"]["y"]])
    obst = np.asarray((obstacles or {}).get("points", np.zeros((0, 3))), dtype=float).reshape(-1, 3)[:, :2]
    best = None
    rows = []
    for k in range(12):
        th = np.radians(k * 30.0)
        u = np.array([np.cos(th), np.sin(th)])
        p = c + rim_radius * u
        outer = c + (rim_radius + 0.03) * u
        # clearance of the outer finger (and the hand body over it) from other objects
        dmin = float(np.min(np.linalg.norm(obst - outer, axis=1))) if len(obst) else 1.0
        # close axis heading folded into (-90, 90]
        hd = (np.degrees(th) + 90.0) % 180.0 - 90.0
        # wrist yaw needed from the start posture, whose jaws close along world y
        yaw_cost = abs(((hd - 90.0) + 90.0) % 180.0 - 90.0) / 90.0
        # facing the robot: u pointing toward -x (robot base at the origin)
        to_base = -p / max(np.linalg.norm(p), 1e-6)
        face_cost = 0.5 * (1.0 - float(u @ to_base))
        # reach: beyond ~0.76 m from the base axis the elbow runs into its stop
        # at grasp height (measured joint4 pinned at 0.80 m), so far bowls are
        # taken on the side nearest the robot
        rp = float(np.linalg.norm(p))
        tilt_cost = 0.0
        if rp > tilt_radius:   # the tilted approach keeps the hand this much closer
            rp -= grip_depth * np.sin(np.radians(tilt_deg))
            tilt_cost = 1.0    # slower (IK legs, larger wrist motion): only when needed
        # past ~0.77 m the elbow nears its stop and the carry out of it stalls
        # (measured joint4 pinned), so reach dominates the side choice there
        reach_cost = 20.0 * max(0.0, rp - 0.74) + 80.0 * max(0.0, rp - 0.77) + tilt_cost
        # carry alignment: the rim pinch resists spin about the vertical through
        # the pinch poorly, and sideways acceleration across the pinch-to-centre
        # line spins the bowl in the jaws (measured: up to 4 cm off at the drop);
        # pinch on the line of the carry so the acceleration acts along it
        carry_cost = 0.0
        if plate_obb is not None:
            dvec = np.array([plate_obb["center"]["x"], plate_obb["center"]["y"]]) - c
            if np.linalg.norm(dvec) > 1e-3:
                dvec /= np.linalg.norm(dvec)
                carry_cost = carry_weight * abs(float(u[0] * dvec[1] - u[1] * dvec[0]))
        cost = carry_cost + yaw_cost + face_cost + reach_cost + (10.0 if dmin < clearance else 0.0) - min(dmin, 0.08)
        rows.append({"deg": k * 30, "dmin": round(dmin, 3), "carry": round(carry_cost, 2), "cost": round(cost, 3)})
        if best is None or cost < best[0]:
            best = (cost, u, p, hd)
    _, u, p, hd = best
    # A parallel jaw is symmetric under a half turn about the approach axis:
    # of the two equivalent wrist rotations take the one nearest the live hand,
    # otherwise the servo is asked for a 180 deg yaw it trades against position.
    cur = ctx.tool("robot.get_ee_pose")["pose"]["rotation"]
    qc = np.array([cur["w"], cur["x"], cur["y"], cur["z"]])
    best_rot, best_dot = None, -1.0
    # Measured on this arm (wrist-camera view at close): the jaws close 90 deg
    # from robot.grasp_frame's reported close_axis_world, so ask for hd - 90.
    for h in (hd - JAW_YAW_FIX_DEG, hd - JAW_YAW_FIX_DEG + 180.0):
        r = ctx.tool("robot.grasp_frame", approach={"x": 0.0, "y": 0.0, "z": -1.0},
                     close_heading_deg=float(h))["rotation"]
        dq = abs(float(np.dot(qc, [r["w"], r["x"], r["y"], r["z"]])))
        if dq > best_dot:
            best_rot, best_dot = r, dq
    rot = best_rot
    # pinch height from the rim actually seen at the grasp side (a bowl resting
    # tilted on the plate rim stands up to 2 cm higher there); nominal otherwise
    rim_z = float(table_z) + rim_height
    pts = np.asarray((bowl_cloud or {}).get("points", np.zeros((0, 3))), dtype=float).reshape(-1, 3)
    if len(pts):
        near = pts[np.linalg.norm(pts[:, :2] - p, axis=1) < 0.02]
        if len(near) >= 15:
            seen = float(np.percentile(near[:, 2], 95))
            if abs(seen - rim_z) < 0.03:
                rim_z = max(rim_z - 0.005, seen)
    zg = rim_z - pinch_depth + grip_depth
    pinch = np.array([p[0], p[1], rim_z - pinch_depth])
    tilt = 0.0
    a = np.array([0.0, 0.0, -1.0])
    if float(np.linalg.norm(p)) > tilt_radius:
        if float(np.linalg.norm(p)) > tilt_radius + 0.06:
            tilt_deg = max(tilt_deg, 35.0)
        # Beyond the top-down reach (the elbow hits its stop ~0.80 m out), lean
        # the fingers outward about the tangential axis: the hand stays
        # grip_depth*sin(tilt) closer to the base while the pads still straddle
        # the wall, their closing axis tilted within the radial-vertical plane.
        out = p / np.linalg.norm(p)
        t_ax = np.array([-out[1], out[0], 0.0])
        R0 = Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]])
        for sgn in (1.0, -1.0):
            Rt = Rotation.from_rotvec(sgn * np.radians(tilt_deg) * t_ax)
            a_try = Rt.apply([0.0, 0.0, -1.0])
            if a_try[:2] @ out > 0:
                R = Rt * R0
                a = a_try
                break
        x, y, z, w = R.as_quat()
        rot = {"x": float(x), "y": float(y), "z": float(z), "w": float(w)}
        tilt = float(tilt_deg)
    ee = pinch - grip_depth * a
    hv = ee - hover_dz * a
    grasp = {"position": {"x": float(ee[0]), "y": float(ee[1]), "z": float(ee[2])}, "rotation": dict(rot)}
    hover = {"position": {"x": float(hv[0]), "y": float(hv[1]), "z": float(hv[2])}, "rotation": dict(rot)}
    log.info("rim_grasp", extra={"data": {"rim_z": rim_z, "center": c.tolist(), "heading": hd, "u": u.tolist(),
                                          "tilt_deg": tilt, "ee": ee.tolist(), "rows": rows}})
    # offset of the HAND from the bowl centre (equals pinch - centre when top-down)
    return {"grasp_pose": grasp, "hover_pose": hover,
            "grasp_offset": {"x": float(ee[0] - c[0]), "y": float(ee[1] - c[1]), "z": 0.0},
            "heading_deg": float(hd), "grasp_z": float(ee[2]),
            "descend_leg": "ik" if tilt > 0 else "cartesian"}
