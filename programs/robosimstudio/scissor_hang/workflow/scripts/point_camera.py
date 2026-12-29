"""Put a wrist camera at a chosen viewpoint looking at a target point.

The camera mount (TCP -> camera) is READ from one observation - the camera's
reported pose and the same arm's ``ee_pose`` - rather than assumed, so the
script works on any hand and keeps working after a camera is re-seated. The
viewpoint is either an explicit ``camera_position`` or ``distance`` along a
``direction`` from the target. The optical axis points at the target; the
image is kept upright by rolling the camera so its image-up is as close as
possible to ``up_hint`` (the world's up unless told otherwise). Looking
straight along ``up_hint`` leaves the roll undefined; the current camera's
image-up is used then.

The hand pose is checked with the arm's own planner (``motion.plan_joint``,
orientation locked, so the roll is checked too, not only the position). With
``move`` the arm goes there at a bounded joint step per waypoint, waits until
its own reading stops changing, and takes an observation only once two
consecutive frames agree - a frame grabbed while the wrist was still swinging
put a real key 12 mm off.
"""

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation


class Output(TypedDict):
    route: str
    reachable: bool
    tcp_pose: dict[str, Any]
    camera_pose: dict[str, Any]
    camera_in_tcp: dict[str, Any]
    position_error_m: float
    rotation_error_deg: float
    target_pixel: list
    in_view: bool
    distance_m: float
    observation: Any
    evidence: str


# ----------------------------------------------------------------------------- pose helpers
def _vec(v: Any) -> np.ndarray:
    if isinstance(v, dict):
        return np.array([v["x"], v["y"], v["z"]], dtype=np.float64)
    return np.asarray(v, dtype=np.float64).reshape(3)


def _mat(pose: Any) -> np.ndarray:
    """{position, rotation{w,x,y,z}} / {"pose": ...} / 4x4 -> 4x4."""
    if isinstance(pose, dict) and "pose" in pose and "position" not in pose:
        pose = pose["pose"]
    if isinstance(pose, dict):
        q = pose["rotation"]
        m = np.eye(4)
        m[:3, :3] = Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()
        m[:3, 3] = _vec(pose["position"])
        return m
    return np.asarray(pose, dtype=np.float64).reshape(4, 4)


def _pose(m: np.ndarray) -> dict[str, Any]:
    x, y, z, w = Rotation.from_matrix(m[:3, :3]).as_quat()
    p = m[:3, 3]
    return {"position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])},
            "rotation": {"w": float(w), "x": float(x), "y": float(y), "z": float(z)}}


def _pose_error(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    dp = float(np.linalg.norm(a[:3, 3] - b[:3, 3]))
    c = (np.trace(a[:3, :3].T @ b[:3, :3]) - 1.0) / 2.0
    return dp, float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def _camera(observation: dict[str, Any], name: str) -> dict[str, Any] | None:
    cams = (observation or {}).get("cameras") or []
    if isinstance(cams, dict):
        cams = [dict(v, name=k) for k, v in cams.items()]
    return next((c for c in cams if c.get("name") == name), None)


def _camera_matrix(cam: dict[str, Any]) -> np.ndarray:
    if cam.get("pose_mat") is not None:
        return np.asarray(cam["pose_mat"], dtype=np.float64)
    return _mat(cam["pose"])


def _ee_matrix(observation: dict[str, Any], arm_id: int) -> np.ndarray | None:
    arms = (observation or {}).get("arms") or []
    for i, a in enumerate(arms):
        if int(a.get("arm_id", i)) == int(arm_id) and a.get("ee_pose") is not None:
            return _mat(a["ee_pose"])
    return None


def camera_in_tcp_from(observation: dict[str, Any], arm_id: int, camera_name: str) -> np.ndarray:
    """The wrist camera's mount, T_tcp_cam = inv(T_world_tcp) @ T_world_cam, from one observation."""
    cam = _camera(observation, camera_name)
    if cam is None:
        raise ValueError(f"no camera named {camera_name!r} in the observation")
    ee = _ee_matrix(observation, arm_id)
    if ee is None:
        raise ValueError(f"the observation carries no ee_pose for arm {arm_id}")
    return np.linalg.inv(ee) @ _camera_matrix(cam)


def look_rotation(cam_pos: np.ndarray, target: np.ndarray, up_hint: np.ndarray,
                  fallback_up: np.ndarray | None = None) -> np.ndarray:
    """OpenCV camera rotation (x right, y down, z forward) at cam_pos looking at target, image-up near up_hint."""
    z = target - cam_pos
    z = z / np.linalg.norm(z)
    up = up_hint - (up_hint @ z) * z
    if np.linalg.norm(up) < 0.1 * np.linalg.norm(up_hint):      # looking (almost) along the hint
        ref = fallback_up if fallback_up is not None else np.array([1.0, 0.0, 0.0])
        up = ref - (ref @ z) * z
        if np.linalg.norm(up) < 1e-6:
            ref = np.array([0.0, 1.0, 0.0])
            up = ref - (ref @ z) * z
    y = -up / np.linalg.norm(up)
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


def project(cam_pose: np.ndarray, intrinsics: Any, point: np.ndarray) -> tuple[np.ndarray, float]:
    """Pixel (u, v) and camera-frame depth of a world point."""
    p = cam_pose[:3, :3].T @ (point - cam_pose[:3, 3])
    k = np.asarray(intrinsics, dtype=np.float64)
    if p[2] <= 1e-6:
        return np.array([np.nan, np.nan]), float(p[2])
    return np.array([k[0, 0] * p[0] / p[2] + k[0, 2], k[1, 1] * p[1] / p[2] + k[1, 2]]), float(p[2])


def _image_size(cam: dict[str, Any]) -> tuple[float, float]:
    """(height, width) from the depth or colour image, else twice the principal point."""
    for key in ("depth", "rgb"):
        a = cam.get(key)
        if isinstance(a, np.ndarray) and a.ndim >= 2:
            return a.shape[0], a.shape[1]
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    return 2.0 * k[1, 2], 2.0 * k[0, 2]


# ----------------------------------------------------------------------------- motion helpers
def _waypoints(traj: Any) -> list:
    wps = (traj or {}).get("waypoints") or []
    return [np.asarray(w.get("positions") if isinstance(w, dict) else w, dtype=np.float64) for w in wps]


def bounded_trajectory(traj: Any, max_joint_step_rad: float) -> dict[str, Any]:
    """Insert joint-space waypoints so no joint moves more than max_joint_step_rad between waypoints.

    A planner may return a handful of waypoints for a large wrist turn; streamed one per control
    step that is a fast swing (3 rad/s tripped a real arm's lag watchdog)."""
    wps = _waypoints(traj)
    if len(wps) < 2 or max_joint_step_rad <= 0:
        return traj
    out = [wps[0]]
    for a, b in zip(wps[:-1], wps[1:]):
        n = int(np.ceil(np.max(np.abs(b - a)) / max_joint_step_rad))
        for k in range(1, max(n, 1) + 1):
            out.append(a + (b - a) * k / max(n, 1))
    return {**traj, "waypoints": [{"positions": q.tolist()} for q in out]}


def wait_still(ctx: Any, arm_id: int, tol_m: float = 0.0003, tol_deg: float = 0.15, chunk: int = 4,
               max_steps: int = 80) -> tuple[int, bool]:
    """Step until the hand's own reported pose stops changing between chunks."""
    prev = _mat(ctx.tool("robot.get_ee_pose", arm_id=arm_id))
    waited = 0
    while waited < max_steps:
        ctx.tool("robot.wait_steps", steps=int(chunk))
        waited += int(chunk)
        cur = _mat(ctx.tool("robot.get_ee_pose", arm_id=arm_id))
        dp, da = _pose_error(prev, cur)
        if dp < tol_m and da < tol_deg:
            return waited, True
        prev = cur
    return waited, False


def _frames_agree(a: dict[str, Any], b: dict[str, Any], tol_m: float) -> bool:
    ta, tb = a.get("frame_time", a.get("timestamp")), b.get("frame_time", b.get("timestamp"))
    if ta is not None and tb is not None and ta == tb:
        return False                       # the same frame delivered twice: not a new one yet
    if a.get("depth") is None or b.get("depth") is None:
        return True
    da = np.asarray(a["depth"], dtype=np.float64)[::8, ::8]
    db = np.asarray(b["depth"], dtype=np.float64)[::8, ::8]
    both = np.isfinite(da) & np.isfinite(db) & (da > 0) & (db > 0)
    if both.sum() < 20:
        return True
    return float(np.median(np.abs(da[both] - db[both]))) < tol_m


def fresh_observation(ctx: Any, camera_name: str, steps: int = 4, tries: int = 5,
                      agree_m: float = 0.002) -> tuple[Any, bool]:
    """An observation whose camera frame was captured after the arm came to rest.

    Two consecutive frames that agree (new frame times, same depth) mean the second was taken of
    the settled scene; a stale frame from the swing differs from the one after it."""
    prev = ctx.tool("robot.get_observation")
    for _ in range(int(tries)):
        ctx.tool("robot.wait_steps", steps=int(steps))
        obs = ctx.tool("robot.get_observation")
        a, b = _camera(prev, camera_name), _camera(obs, camera_name)
        if a is None or b is None or _frames_agree(a, b, agree_m):
            return obs, True
        prev = obs
    return prev, False


def check_reach(ctx: Any, pose: np.ndarray, arm_id: int, waypoints: int, max_pos_m: float,
                max_rot_deg: float, joint_limits: Any = None, limit_margin_deg: float = 4.0) -> tuple[bool, dict, str]:
    """motion.plan_joint with the orientation locked; reachable when it lands within the tolerances
    and no waypoint comes within limit_margin_deg of a given joint limit."""
    try:
        plan = ctx.tool("motion.plan_joint", pose=_pose(pose), arm_id=arm_id, orientation="lock",
                        num_waypoints=int(waypoints))
    except Exception as exc:                           # a refusal is an unreachable pose
        return False, {}, f"planner refused: {str(exc)[:160]}"
    plan = plan if isinstance(plan, dict) else {}
    perr = float(plan.get("position_error_m", 0.0) or 0.0)
    rerr = float(np.degrees(float(plan.get("rotation_error_rad", 0.0) or 0.0)))
    if not plan.get("planned", True):
        return False, plan, f"not planned ({plan.get('reason', '')})"
    if perr > max_pos_m or rerr > max_rot_deg:
        return False, plan, f"IK lands {perr * 1000:.1f} mm / {rerr:.1f} deg off"
    if joint_limits is not None:
        lim = np.asarray(joint_limits, dtype=np.float64).reshape(-1, 2)
        m = np.radians(limit_margin_deg)
        for q in _waypoints(plan.get("trajectory")):
            n = min(len(q), len(lim))
            if np.any(q[:n] < lim[:n, 0] + m) or np.any(q[:n] > lim[:n, 1] - m):
                return False, plan, f"path runs a joint within {limit_margin_deg:.0f} deg of its limit"
    return True, plan, ""


# ----------------------------------------------------------------------------- the node
def run(
    ctx: NodeContext,
    target: Any,
    camera_name: str,
    arm_id: int = 0,
    observation: dict[str, Any] | None = None,
    camera_position: Any = None,
    direction: Any = None,
    distance: float = 0.25,
    distances: Any = None,
    up_hint: Any = (0.0, 0.0, 1.0),
    camera_in_tcp: Any = None,
    move: bool = False,
    check_reachability: bool = True,
    waypoints: int = 30,
    max_position_error_m: float = 0.004,
    max_rotation_error_deg: float = 3.0,
    joint_limits: Any = None,
    limit_margin_deg: float = 4.0,
    max_joint_step_rad: float = 0.02,
    arrival_tol_m: float = 0.005,
    arrival_tol_deg: float = 3.0,
    fresh_frame_steps: int = 4,
    max_steps_per_waypoint: int = 0,
    still_chunk: int = 4,
) -> Output:
    """Hand pose that puts ``camera_name`` at a viewpoint looking at ``target``; optionally go there.

    Args:
        target: World point to look at.
        camera_position: Where the camera should be. Overrides direction/distance.
        direction: From the target toward the camera; the camera sits ``distance`` along it.
            Neither given: the camera keeps its current bearing to the target at ``distance``.
        distances: Further distances to try, in order, when the first viewpoint is unreachable.
        up_hint: World direction the top of the image should face (roll reference).
        camera_in_tcp: A known mount (pose or 4x4) instead of reading it from the observation.
        move: Execute the move, wait until still, and return a fresh observation.
        joint_limits: Optional [[lo, hi], ...] per joint to keep the path off the limits.
        max_joint_step_rad: Largest joint change between streamed waypoints when moving.
    """
    obs = observation if observation is not None else ctx.tool("robot.get_observation")
    cam = _camera(obs, camera_name)
    if cam is None:
        raise ValueError(f"no camera named {camera_name!r} in the observation")
    mount = _mat(camera_in_tcp) if camera_in_tcp is not None else camera_in_tcp_from(obs, arm_id, camera_name)
    cam_now = _camera_matrix(cam)
    t = _vec(target)
    up = _vec(up_hint)
    up = up / np.linalg.norm(up)

    if camera_position is not None:
        views = [_vec(camera_position)]
    else:
        if direction is not None:
            v = _vec(direction)
        else:
            v = cam_now[:3, 3] - t
        v = v / np.linalg.norm(v)
        ds = [float(distance)] + [float(d) for d in (distances or []) if float(d) != float(distance)]
        views = [t + d * v for d in ds]

    last = ""
    chosen = None
    for c in views:
        rot = look_rotation(c, t, up, fallback_up=-cam_now[:3, 1])
        cam_pose = np.eye(4)
        cam_pose[:3, :3], cam_pose[:3, 3] = rot, c
        tcp = cam_pose @ np.linalg.inv(mount)
        if not check_reachability and not move:
            chosen = (c, cam_pose, tcp, {}, True)
            break
        ok, plan, why = check_reach(ctx, tcp, arm_id, waypoints, max_position_error_m, max_rotation_error_deg,
                                    joint_limits, limit_margin_deg)
        if ok:
            chosen = (c, cam_pose, tcp, plan, True)
            break
        last = why
        if chosen is None:
            chosen = (c, cam_pose, tcp, plan, False)

    c, cam_pose, tcp, plan, reachable = chosen
    perr = float((plan or {}).get("position_error_m", 0.0) or 0.0)
    rerr = float(np.degrees(float((plan or {}).get("rotation_error_rad", 0.0) or 0.0)))
    out_obs = None
    route = "aimed" if reachable else "unreachable"
    evidence = (f"camera {np.linalg.norm(c - t) * 1000:.0f} mm from the target; "
                + ("hand pose reachable" if reachable else f"unreachable: {last}"))
    if move and reachable:
        traj = bounded_trajectory(plan.get("trajectory"), max_joint_step_rad)
        ctx.tool("robot.execute_trajectory", trajectory=traj, arm_id=arm_id,
                 max_steps_per_waypoint=int(max_steps_per_waypoint))
        waited, still = wait_still(ctx, arm_id, chunk=int(still_chunk))
        got = _mat(ctx.tool("robot.get_ee_pose", arm_id=arm_id))
        perr, rerr = _pose_error(got, tcp)
        cam_pose = got @ mount
        out_obs, fresh = fresh_observation(ctx, camera_name, steps=fresh_frame_steps)
        landed = perr <= arrival_tol_m and rerr <= arrival_tol_deg
        route = "arrived" if landed else "missed"
        evidence += (f"; moved, landed {perr * 1000:.1f} mm / {rerr:.1f} deg off after {waited} settle steps"
                     f"{'' if still else ' (still moving at the wait limit)'}"
                     f"{'' if fresh else '; frames never agreed - the view may be stale'}")
    uv, depth = project(cam_pose, cam["intrinsics"], t)
    h, w = _image_size(cam)
    in_view = bool(depth > 0 and np.all(np.isfinite(uv)) and 0 <= uv[0] < w and 0 <= uv[1] < h)
    return {
        "route": route, "reachable": bool(reachable), "tcp_pose": _pose(tcp), "camera_pose": _pose(cam_pose),
        "camera_in_tcp": _pose(mount), "position_error_m": float(perr), "rotation_error_deg": float(rerr),
        "target_pixel": [float(uv[0]), float(uv[1])], "in_view": in_view,
        "distance_m": float(np.linalg.norm(cam_pose[:3, 3] - t)), "observation": out_obs, "evidence": evidence,
    }
