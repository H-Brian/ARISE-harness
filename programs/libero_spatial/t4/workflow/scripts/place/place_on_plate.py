"""Carry the bowl over the plate (bowl centre over plate centre, keeping the radial
grasp offset), lower it until its base is just at the plate rim height, open and
back off upward."""
import logging
import numpy as np
from typing import TypedDict
from gap import NodeContext


def _move(ctx, pose, log=None, max_steps=0, tol=0.0, linear=True):
    """Servo to a pose; a stall on contact is an expected outcome, verified by the caller."""
    try:
        if linear:
            ctx.tool("robot.go_to_pose_cartesian", pose=pose)
        else:
            ctx.tool("robot.go_to_pose", pose=pose, max_steps=int(max_steps), tolerance=float(tol))
        return "ok"
    except Exception as e:  # ToolError: stall / budget
        if log is not None:
            log.info("move_stalled", extra={"data": {"err": str(e)[:300]}})
        return "stalled"

log = logging.getLogger(__name__)


class Output(TypedDict):
    status: str


def _quat_to_mat(q):
    x, y, z, w = q["x"], q["y"], q["z"], q["w"]
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _held_bowl_center(ctx, z_lo, z_hi, dump="", hand_row=420):
    """Wrist RGB-D: bowl points are the textured porcelain between the plate and the
    hand; the rim (their highest band) is circle-fitted to give the bowl centre."""
    obs = ctx.tool("robot.get_observation")
    cam = next(c for c in obs["cameras"] if c["name"] == "robot0_eye_in_hand")
    d = np.asarray(cam["depth"], dtype=float)
    rgb = np.asarray(cam["rgb"]).astype(float)
    K = np.asarray(cam["intrinsics"], dtype=float)
    t = np.array([cam["pose"]["position"][k] for k in "xyz"], float)
    Rm = _quat_to_mat(cam["pose"]["rotation"])
    H, W = d.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    P = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], -1) @ Rm.T + t
    if dump:
        np.save(dump + "/held_rgb.npy", rgb.astype(np.uint8)); np.save(dump + "/held_P.npy", P.astype(np.float32))
    # the bowl's glazed rim is a thin yellow line: its pixels, back-projected, lie on the rim circle
    yel = ((rgb[..., 0] > 150) & (rgb[..., 1] > 150) & (rgb[..., 2] < 110) & (v < hand_row)
           & (P[..., 2] > z_lo) & (P[..., 2] < z_hi))
    rim = P[yel][:, :2]
    log.info("held_pts", extra={"data": {"n": int(len(rim)), "z_lo": z_lo, "z_hi": z_hi}})
    if len(rim) < 60:
        return None
    A = np.c_[2 * rim, np.ones(len(rim))]
    sol = np.linalg.lstsq(A, (rim ** 2).sum(1), rcond=None)[0]
    r = float(np.sqrt(max(sol[2] + sol[:2] @ sol[:2], 0)))
    ztop = float(np.median(P[yel][:, 2]))
    log.info("held_fit", extra={"data": {"r": r, "ztop": ztop, "n_rim": int(len(rim))}})
    if not (0.048 < r < 0.06):
        return None
    return [float(sol[0]), float(sol[1]), ztop]


def run(ctx: NodeContext, plate_center: dict, radial: dict, rotation: dict, carry_z: float,
        grasp_tcp_z: float, bowl_rim_z: float, rim_radius: float = 0.047,
        bowl_height: float = 0.0505, release_dz: float = -0.003, above_dz: float = 0.05,
        open_settle: int = 8, retreat_dz: float = 0.05, settle_steps: int = 5,
        debug_dump: str = "", clear_frac: float = 0.4) -> Output:
    tx = plate_center["x"] + rim_radius * radial["x"]
    ty = plate_center["y"] + rim_radius * radial["y"]
    # TCP height above the bowl's base, as actually grasped
    tcp_to_bottom = grasp_tcp_z - (bowl_rim_z - bowl_height)
    z_rel = plate_center["z"] + release_dz + tcp_to_bottom
    # carry: straight to a point just above the release pose (the lift already cleared the drawer)
    # level leg at carry height until the bowl is clear of the drawer front, then descend diagonally
    ee0 = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    wx = ee0["x"] + clear_frac * (tx - ee0["x"])
    wy = ee0["y"] + clear_frac * (ty - ee0["y"])
    _move(ctx, {"position": {"x": wx, "y": wy, "z": carry_z}, "rotation": rotation}, log, tol=0.02)
    _move(ctx, {"position": {"x": tx, "y": ty, "z": z_rel + above_dz}, "rotation": rotation}, log, tol=0.01)
    # look down with the wrist camera at the held bowl and correct for how it hangs in the jaws
    corr = _held_bowl_center(ctx, z_lo=plate_center["z"] + 0.015, z_hi=z_rel + above_dz - 0.03, dump=debug_dump)
    if corr is not None:
        ee_now = ctx.tool("robot.get_ee_pose")["pose"]["position"]
        off_x, off_y = corr[0] - ee_now["x"], corr[1] - ee_now["y"]
        if (off_x ** 2 + off_y ** 2) ** 0.5 < 0.12:
            tx, ty = plate_center["x"] - off_x, plate_center["y"] - off_y
        # release height from the seen rim: base = rim - bowl height
        bottom_now = corr[2] - bowl_height
        z_seen = ee_now["z"] - (bottom_now - (plate_center["z"] + release_dz))
        if abs(z_seen - z_rel) < 0.02:
            z_rel = z_seen
        log.info("held_bowl", extra={"data": {"center": corr, "ee": ee_now, "new_target": [tx, ty, z_rel]}})
        _move(ctx, {"position": {"x": tx, "y": ty, "z": z_rel + above_dz}, "rotation": rotation}, log,
              max_steps=20, tol=0.004, linear=False)
    _move(ctx, {"position": {"x": tx, "y": ty, "z": z_rel}, "rotation": rotation}, log, max_steps=15, tol=0.004, linear=False)
    ee = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    ctx.tool("robot.open_gripper", settle_steps=open_settle)
    # back straight off so the jaws no longer touch the rim, then let the bowl settle
    _move(ctx, {"position": {"x": tx, "y": ty, "z": z_rel + retreat_dz}, "rotation": rotation}, log,
          max_steps=12, tol=0.01, linear=False)
    ctx.tool("robot.wait_steps", steps=settle_steps)
    log.info("place", extra={"data": {"target": [tx, ty, z_rel], "ee": ee}})
    return {"status": "released"}
