"""Check, from the scene camera's depth, that the top drawer now stands open, and where its floor is.

With the drawer out, the camera looks down into it: in front of the cabinet
face, at the handle's width, depth points appear at drawer-floor height
(well above the table). Their count says whether the drawer is open, their
median height gives the floor, and their outermost reach gives the inside
of the drawer front. The opening used for placement is the hand's pull
distance when the camera agrees with it, else the camera's value."""
from typing import Any, TypedDict
import logging
import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    opening_m: float
    front_y: float
    target_x: float
    target_y: float
    floor_z: float
    evidence: str


def _world(cam):
    depth = np.asarray(cam["depth"], dtype=np.float64)
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0)
    z = np.where(valid, depth, 0.0)
    pc = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], -1)
    r, p = cam["pose"]["rotation"], cam["pose"]["position"]
    R = Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix()
    return (pc @ R.T + np.array([p["x"], p["y"], p["z"]]))[valid]


def run(ctx: NodeContext, face_y: float, drawer_center_x: float, cabinet_top_z: float, pulled_m: float,
        min_opening_m: float = 0.10, max_opening_m: float = 0.16, interior_from_front_m: float = 0.085,
        floor_below_top_m: float = 0.064, min_floor_px: int = 1500, camera_name: str = "agentview") -> Output:
    obs = ctx.tool("robot.get_observation")
    cams = obs.get("cameras") or []
    if isinstance(cams, dict):
        cams = list(cams.values())
    cam = next((c for c in cams if c.get("name") == camera_name), None)
    P = _world(cam)
    tz = float(cabinet_top_z)
    nominal_floor = tz - floor_below_top_m
    # only the part of the drawer just in front of the cabinet face: the hand, still near the handle,
    # stands further out and must not be mistaken for the drawer floor
    sel = (np.abs(P[:, 0] - drawer_center_x) < 0.07) & (P[:, 1] > face_y + 0.01) & (P[:, 1] < face_y + 0.12) \
        & (P[:, 2] > nominal_floor - 0.012) & (P[:, 2] < nominal_floor + 0.012)
    F = P[sel]
    n = int(len(F))
    if n < min_floor_px:
        ev = f"only {n} drawer-floor points in front of the face"
        log.info("drawer", extra={"data": {"evidence": ev, "pulled_m": pulled_m}})
        raise RuntimeError(f"top drawer not open: {ev} (hand pulled {pulled_m:.3f} m)")
    floor_z = float(np.median(F[:, 2]))
    reach = float(np.percentile(F[:, 1], 98)) - float(face_y)
    pulled = float(np.clip(pulled_m, 0.0, max_opening_m))
    # the camera window ends 12 cm out: a floor seen all the way out confirms the hand's pull distance
    opening = pulled if reach > 0.105 else float(min(reach, pulled))
    ev = f"{n} floor points at z {floor_z:.4f}, camera reach {reach:.3f}, pulled {pulled_m:.3f} -> opening {opening:.3f}"
    route = "open" if opening >= min_opening_m else "not_open"
    front = float(face_y) + opening
    out = {"route": route, "opening_m": opening, "front_y": front, "target_x": float(drawer_center_x),
           "target_y": front - interior_from_front_m, "floor_z": floor_z, "evidence": ev}
    log.info("drawer", extra={"data": out})
    if route != "open":
        raise RuntimeError(f"top drawer not open far enough: {ev}")
    return out
