"""Does a bottle now lie on the rack's top board, and is the start spot empty?

From the fixed agentview camera's depth: points standing 1-7 cm proud of the perceived board plane
in a strip running up-slope from the lip at the board's x centre are the bottle lying in a groove;
points 10-17 cm above the table at the bottle's start spot would be the bottle still standing."""

import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    on_rack: bool
    n_on_board: int
    n_at_start: int
    evidence: str


def _vec(d):
    return np.array([d["x"], d["y"], d["z"]], dtype=float)


def _world_points(cam: dict) -> np.ndarray:
    depth = np.asarray(cam["depth"], dtype=np.float64)
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0)
    z = np.where(valid, depth, 0.0)
    pc = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], axis=-1)
    rot, pos = cam["pose"]["rotation"], cam["pose"]["position"]
    r = Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]]).as_matrix()
    return (pc @ r.T + np.array([pos["x"], pos["y"], pos["z"]]))[valid]


def run(ctx: NodeContext, observation: dict, lip_point: dict, up_slope: dict, normal: dict, x_axis: dict,
        start_top: dict, table_z: float, min_points: int = 150, half_width_m: float = 0.10) -> Output:
    cam = next(c for c in observation["cameras"] if c["name"] == "agentview")
    p = _world_points(cam)
    lip, u, n, xa = _vec(lip_point), _vec(up_slope), _vec(normal), _vec(x_axis)
    d = p - lip
    s, t, hgt = d @ u, d @ xa, d @ n
    on = (s > -0.01) & (s < 0.12) & (np.abs(t) < half_width_m) & (hgt > 0.012) & (hgt < 0.07)
    st = _vec(start_top)
    r = np.hypot(p[:, 0] - st[0], p[:, 1] - st[1])
    at_start = (r < 0.03) & (p[:, 2] - table_z > 0.10) & (p[:, 2] - table_z < 0.18)
    n_on, n_st = int(on.sum()), int(at_start.sum())
    ok = n_on >= min_points and n_st < 20
    ev = f"{n_on} depth points proud of the board strip, {n_st} at the bottle's start spot"
    log.info("verify", extra={"data": {"n_on_board": n_on, "n_at_start": n_st, "ok": ok}})
    return {"on_rack": bool(ok), "n_on_board": n_on, "n_at_start": n_st, "evidence": ev}
