"""Re-find the handle bar after the pull from the fixed cameras and measure how far the drawer
actually opened (the bar's displacement along the cabinet front axis)."""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    bar_open: list
    opened_m: float
    source: str


def _points(cam):
    dep = np.asarray(cam["depth"], dtype=np.float64)
    if dep.ndim == 3:
        dep = dep[..., 0]
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = dep.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(dep) & (dep > 0.05) & (dep < 5.0)
    z = np.where(valid, dep, 0.0)
    c = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], axis=-1)
    r, p = cam["pose"]["rotation"], cam["pose"]["position"]
    rot = Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix()
    return c @ rot.T + np.array([p["x"], p["y"], p["z"]]), valid


def run(ctx: NodeContext, drawer: dict, table_z: float, hand_opened_m: float, slack_m: float = 0.013,
        limit_m: float = 0.135) -> Output:
    f = np.asarray(drawer["front"], dtype=float)
    lat = np.asarray(drawer["lateral"], dtype=float)
    bar0 = np.asarray(drawer["bar"], dtype=float)
    obs = ctx.tool("robot.get_observation")
    cams = obs["cameras"] if not isinstance(obs["cameras"], dict) else list(obs["cameras"].values())
    pts = []
    for cam in cams:
        if cam.get("name") not in ("agentview", "frontview"):
            continue
        P, valid = _points(cam)
        rgb = np.asarray(cam["rgb"]).astype(np.int32)
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        tan = (r - b > 40) & (g - b > 15) & (r - g < 70) & (r - g > 15)
        H = P[..., 2] - table_z
        m = valid & tan & (H > 0.085) & (H < 0.145)
        pts.append(P[m])
    Q = np.concatenate(pts) if pts else np.zeros((0, 3))
    rel = Q[:, :2] - bar0[:2]
    s = rel @ f
    lt = rel @ lat
    keep = (np.abs(lt) < 0.09) & (s > -0.02) & (s < 0.20)
    Q, s, lt = Q[keep], s[keep], lt[keep]
    est = None
    if len(Q) >= 30:
        bar = s > s.max() - 0.012
        if bar.sum() >= 10:
            est = float(np.median(s[bar]))
    hand_est = float(np.clip(hand_opened_m - slack_m, 0.0, limit_m))
    if est is None or est < -0.01 or est > limit_m + 0.02:
        opened, src = hand_est, "hand"
    else:
        opened, src = float(np.clip(est, 0.0, limit_m)), "vision"
    bar_open = (bar0 + np.array([f[0], f[1], 0.0]) * opened).tolist()
    log.info("drawer open", extra={"data": {"vision_m": est, "hand_m": hand_est, "used": src, "n": int(len(Q))}})
    return {"bar_open": bar_open, "opened_m": opened, "source": src}
