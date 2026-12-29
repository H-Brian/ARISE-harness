"""Carry the held peg to the hole's axis and push it in (executing-feature-mating, specialised): the TCP pose
for a head position d along the hole axis is the hole entrance + d * axis minus the head's offset in the TCP
frame (from the grasp), with the hand turned so the peg's axis lies along the hole axis. Far stand-off (turn
there), near stand-off (straight short leg - the servo shrinks the lateral error in proportion), then one
straight push to depth. Arrival is the hand's own pose reading; no contact or simulator signal is read."""
import os
import sys
from typing import Any, TypedDict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import logging  # noqa: E402

import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
import pegvision as pv  # noqa: E402
from gap import NodeContext  # noqa: E402

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    final_pose: dict
    depth_reached_m: float
    lateral_mm: float
    evidence: str


def tcp_for(hole: dict, head_in_tcp: Any, yaw: float, d: float, side: float = 0.0, height: float = 0.0,
            axis_in_tcp: Any = None) -> np.ndarray:
    """TCP pose that puts the head at depth d on the hole axis, offset by (side, height) in the face frame, with
    the hand turned (from straight down at ``yaw``) by the least rotation that lays the peg's measured axis along
    the hole axis."""
    e = pv.vec(hole["entrance"])
    ax = pv.vec(hole["axis"])
    ax[2] = 0.0
    ax /= np.linalg.norm(ax)
    right = np.cross(ax, np.array([0.0, 0.0, 1.0]))
    T = np.eye(4)
    R0 = pv.topdown_rot(yaw)
    if axis_in_tcp is not None:
        a = R0 @ (np.asarray(axis_in_tcp, dtype=np.float64) / np.linalg.norm(axis_in_tcp))
        v = np.cross(a, ax)
        sn, cs_ = np.linalg.norm(v), float(a @ ax)
        if sn > 1e-9:
            R0 = Rotation.from_rotvec(v / sn * np.arctan2(sn, cs_)).as_matrix() @ R0
    T[:3, :3] = R0
    T[:3, 3] = (e + d * ax + side * right + np.array([0.0, 0.0, height])
                - T[:3, :3] @ np.asarray(head_in_tcp, dtype=np.float64))
    return T


def head_state(T: np.ndarray, hole: dict, head_in_tcp: Any) -> tuple[float, float, float]:
    """(depth along the axis, sideways, height) of the predicted head relative to the entrance."""
    e = pv.vec(hole["entrance"])
    ax = pv.vec(hole["axis"])
    ax[2] = 0.0
    ax /= np.linalg.norm(ax)
    right = np.cross(ax, np.array([0.0, 0.0, 1.0]))
    h = T[:3, :3] @ np.asarray(head_in_tcp, dtype=np.float64) + T[:3, 3] - e
    return float(h @ ax), float(h @ right), float(h[2])


def run(ctx: NodeContext, hole_entrance: Any, hole_axis: Any, peg_half_length: float, head_in_tcp: Any,
        insert_yaw: float, axis_in_tcp: Any = None, peg_half_width: float = 0.0, far_standoff_m: float = 0.105,
        extra_depth_m: float = 0.004, cross_start_m: float = 0.040, cross_end_m: float = 0.005,
        inner_leg_m: float = 0.045, leg_steps: int = 35,
        entered_m: float = 0.020, inner_steps: int = 25, cross_steps: int = 15, first_inner_steps: int = 5, slip_allow_m: float = 0.008, slip_jam_m: float = 0.005, tail_bias_m: float = -0.0017, max_search: int = 4,
        search_offsets: Any = ((0.003, 0.0), (-0.003, 0.0), (0.0055, 0.0), (-0.0055, 0.0), (0.0, 0.003)), gain: float = 1.0, max_corr_m: float = 0.008,
        settle_rot_deg: float = 1.0, remeasure: bool = True, arm_id: int = 0) -> Output:
    L = float(peg_half_length)
    hole = {"entrance": hole_entrance, "axis": hole_axis}
    legs = []

    head_in_tcp = [float(v) for v in head_in_tcp]
    state = {"rot": 0.0, "measures": 0, "slip": 0.0}
    sgn = 1.0 if head_in_tcp[1] > 0 else -1.0

    def landmark_now():
        """(landmark kind, its place along the bar in the TCP frame) or (None, None)."""
        obs = ctx.tool("robot.get_observation")
        cam = pv.cam_by_name(obs, "hand_camera")
        if cam is None or peg_half_width <= 0:
            return None, None, None
        m = pv.measure_held(cam, pv.ee_matrix(ctx, arm_id), float(peg_half_width), head_in_tcp[1],
                            head_prior=head_in_tcp, axis_prior=axis_in_tcp)
        if not m.get("found"):
            return None, None, m
        return m.get("landmark"), m.get("y_landmark"), m

    def slip_now() -> float:
        """How far the bar has slid back into the jaws (m, + = head pushed toward the hand), from where its
        landmark is seen against where the current head estimate puts it; 0 when no landmark is seen."""
        kind, y_l, _ = landmark_now()
        if kind is None:
            return 0.0
        ref = state.get("ref")
        if ref is not None and ref[0] == kind:          # the same landmark seen at the stand-off
            return float(sgn * (ref[1] - y_l) - sgn * (ref[2] - head_in_tcp[1]))
        if ref is None and kind == "colour boundary":   # the centre came into view: the bar slid back
            expect = head_in_tcp[1] - sgn * L
            return float(sgn * (expect - y_l)) if sgn * (expect - y_l) > 0.008 else 0.0
        return 0.0

    def look() -> None:
        """Re-measure the bar in the hand (it can pivot in the jaws while carried); keep the last on failure."""
        nonlocal head_in_tcp, axis_in_tcp
        if not remeasure or peg_half_width <= 0:
            return
        obs = ctx.tool("robot.get_observation")
        cam = pv.cam_by_name(obs, "hand_camera")
        if cam is None:
            return
        m = pv.measure_held(cam, pv.ee_matrix(ctx, arm_id), float(peg_half_width), head_in_tcp[1],
                            head_prior=head_in_tcp, axis_prior=axis_in_tcp)
        if m.get("found") and m.get("landmark") and state.get("ref") is None:
            state["ref"] = (m["landmark"], float(m["y_landmark"]), head_in_tcp[1])   # slip reference
        if m.get("found") and m["top_points"] >= 8000 and abs(m["yaw_deg"]) < 6 and abs(m["pitch_deg"]) < 15:
            # vertical (the bar pivots down in the jaws while carried) from the look; sideways (it also twists
            # when the wrist turns) blended with the running estimate, by how far the look extrapolates
            w = 0.5 if sgn > 0 else 0.75
            a_old = np.asarray(axis_in_tcp, dtype=float)
            a_new = np.asarray(m["axis_in_tcp"], dtype=float)
            sx = w * a_new[0] / abs(a_new[1]) + (1 - w) * a_old[0] / abs(a_old[1])
            ax = np.array([sx, np.sign(a_old[1]), a_new[2] / abs(a_new[1])])
            axis_in_tcp = (ax / np.linalg.norm(ax)).tolist()
            hx = w * float(m["head_in_tcp"][0]) + (1 - w) * head_in_tcp[0]
            head_in_tcp = [hx, head_in_tcp[1], float(m["head_in_tcp"][2])]
            state["measures"] += 1

    def note(name: str, T: np.ndarray, res: dict) -> tuple[float, float, float]:
        got = pv.ee_matrix(ctx, arm_id)
        dd, s, z = head_state(got, hole, head_in_tcp)
        rv = np.degrees(Rotation.from_matrix(T[:3, :3].T @ got[:3, :3]).as_rotvec())
        state["rot"] = float(np.linalg.norm(rv))
        perr = T[:3, :3].T @ (got[:3, 3] - T[:3, 3])
        log.info("leg", extra={"data": {"leg": name, "depth": dd, "side": s, "height": z,
                                        "rot_err_tool_deg": rv.tolist(), "pos_err_tool_mm": (perr * 1000).tolist()}})
        legs.append(f"{name}: {res['status'][:24]} head depth {dd * 1000:.1f} side {s * 1000:.1f} "
                    f"height {z * 1000:.1f} mm, rot {np.linalg.norm(rv):.2f} deg")
        return dd, s, z

    # carry: turn to the insertion heading on the way to the far stand-off (the wrist turns the joint-7 way)
    T = tcp_for(hole, head_in_tcp, insert_yaw, -far_standoff_m, axis_in_tcp=axis_in_tcp)
    note("far", T, pv.servo_turning(ctx, T, float(insert_yaw), arm_id))
    # push along the axis in legs short enough that no axis of the servo's step saturates (a saturated axis bends
    # the path off the line); each leg starts where the last one stopped, without waiting (a loaded hand sags
    # while it holds still)
    # integral correction: the servo stops inside its tolerance with a steady sideways / vertical residual (and a
    # loaded hand sags); each leg's target is shifted by the residual the hand's own reading showed so far
    goal = L + extra_depth_m
    d = -far_standoff_m
    look()
    dd, s, z = head_state(pv.ee_matrix(ctx, arm_id), hole, head_in_tcp)
    cs, cz = 0.0, 0.0
    # leg ends: stand-off stops for re-measuring and correcting, then one leg that crosses the face in its middle
    # (a leg starts with a few-mm sideways transient that dies out within ~25 mm - never start one at the face)
    stops = [v for v in (-0.070, -cross_start_m) if v > d + 0.005]
    stops.append(cross_end_m)
    while stops[-1] < goal - 1e-6:
        stops.append(min(goal, stops[-1] + inner_leg_m))
    i = 0
    tries = 0
    while i < len(stops):
        d = stops[i]
        if dd < -0.005:
            look()
            dd, s, z = head_state(pv.ee_matrix(ctx, arm_id), hole, head_in_tcp)
        # correct only while the head is outside (inside, the hole guides it) and once the wrist has finished
        # turning (a leg that ends mid-turn shows a residual the next leg removes by itself)
        if dd < 0.0 and state["rot"] < settle_rot_deg:
            cs = float(np.clip(cs - gain * s, -max_corr_m, max_corr_m))
            cz = float(np.clip(cz - gain * z, -max_corr_m, max_corr_m))
        ox, oz = search_offsets[tries - 1] if tries > 0 else (0.0, 0.0)
        T = tcp_for(hole, head_in_tcp, insert_yaw, d, cs + ox, cz + oz, axis_in_tcp=axis_in_tcp)
        inner = d > cross_end_m + 1e-6
        crossing = abs(d - cross_end_m) < 1e-6
        first_inner = inner and stops[i - 1] <= cross_end_m + 1e-6
        budget = cross_steps if crossing else (first_inner_steps if first_inner else (inner_steps if inner else leg_steps))
        res = pv.servo(ctx, T, arm_id, max_steps=budget)
        dd, s, z = note(f"push@{d * 1000:.0f}" + (f"/try{tries}" if tries else ""), T, res)
        # a crossing leg that does not converge, or a first leg inside that does not get in, means the head is
        # held at the face; stop pushing at once (every tick against the face slides the bar back in the jaws)
        jam = (crossing and res["status"] != "reached" and dd < 0.0) or (first_inner and dd < entered_m)
        if (crossing or first_inner) and not jam:
            # the hand may have advanced only because the bar slid back through the jaws
            sl = slip_now()
            if sl > slip_jam_m:
                jam = True
                legs.append(f"bar slid {sl * 1000:.1f} mm in the jaws")
        if jam:
            sl = slip_now()
            if sl > 0.002:                             # keep the head estimate honest for the next try
                head_in_tcp = [head_in_tcp[0], head_in_tcp[1] - sgn * sl, head_in_tcp[2]]
                state["slip"] += sl
        if jam and tries < max_search:
            # the first leg past the face did not get in: the head is held at the face by an error larger than
            # the clearance. Back off to the crossing start, shift across the face, cross again.
            tries += 1
            # each push against the face slides the bar back in the jaws a little: go deeper to make up for it
            goal = L + extra_depth_m + slip_allow_m * tries
            stops = [v for v in stops if v <= cross_end_m + 1e-6]
            while stops[-1] < goal - 1e-6:
                stops.append(min(goal, stops[-1] + inner_leg_m))
            i = stops.index(-cross_start_m)
            dd = -1.0                                  # skip the re-measure/correction on the way back
            state["rot"] = 99.0
            continue
        i += 1
    # after the last leg: if the bar slid while going in, push on by the slip (once)
    sl = slip_now()
    if sl > 0.003:
        head_in_tcp = [head_in_tcp[0], head_in_tcp[1] - sgn * sl, head_in_tcp[2]]
        ox, oz = search_offsets[tries - 1] if tries > 0 else (0.0, 0.0)
        T = tcp_for(hole, head_in_tcp, insert_yaw, goal, cs + ox, cz + oz, axis_in_tcp=axis_in_tcp)
        dd, s, z = note(f"push@{goal * 1000:.0f}+slip{sl * 1000:.0f}", T, pv.servo(ctx, T, arm_id, max_steps=inner_steps))
    if tries:
        cs, cz = cs + search_offsets[tries - 1][0], cz + search_offsets[tries - 1][1]
        legs.append(f"entered after {tries} shifted tries")
    if dd < L - 0.010:
        raise RuntimeError(f"jammed: head reached depth {dd * 1000:.1f} mm of {goal * 1000:.1f} "
                           f"(side {s * 1000:.1f}, height {z * 1000:.1f} mm); " + "; ".join(legs))
    got = pv.ee_matrix(ctx, arm_id)
    legs.append(f"{state['measures']} in-hand re-measurements")
    return {"route": "inserted", "final_pose": pv.pose_dict(got), "depth_reached_m": dd,
            "lateral_mm": float(np.hypot(s, z) * 1000), "evidence": "; ".join(legs)}
