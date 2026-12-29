"""Locate the plate and the black bowl next to it from agentview RGB-D (no prompt).

Adapted from perceiving-objects-by-height: every agentview depth pixel is
back-projected to the connector frame and given its height above the fitted
table plane. Objects are separated in a top-down occupancy grid (so bowls that
touch in the image do not merge). Classification is geometric:

* plate  - a flat (< 30 mm tall) footprint 110-170 mm across;
* bowl   - a 40-65 mm tall footprint whose top rim fits a ~47 mm circle.

The bowl to pick is the bowl candidate whose rim-circle centre is nearest the
plate centre ("the black bowl next to the plate"). Bowl and plate centres come
from algebraic circle fits on the rim points, which are visible all round from
the elevated agentview camera.
"""
import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.ndimage import binary_closing, binary_dilation, label
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)

GRID = 0.005            # top-down occupancy cell [m]
BOWL_R = 0.047          # outer rim radius of the bowl asset [m]


class Output(TypedDict):
    route: str
    bowl_obb: dict
    bowl_mask: Any
    bowl_cloud: dict
    plate_obb: dict
    plate_mask: Any
    obstacles: dict
    table_z: float
    evidence: str


def _pose_matrix(pose):
    r, p = pose["rotation"], pose["position"]
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix()
    m[:3, 3] = [p["x"], p["y"], p["z"]]
    return m


def _world(frame):
    d = np.asarray(frame["depth"], dtype=np.float64)
    if d.ndim == 3:
        d = d[..., 0]
    k = np.asarray(frame["intrinsics"], dtype=np.float64)
    h, w = d.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(d) & (d > 0.05) & (d < 3.0)
    z = np.where(valid, d, 0.0)
    cam = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], axis=-1)
    m = _pose_matrix(frame["pose"])
    return cam @ m[:3, :3].T + m[:3, 3], valid


def _circle_fit(xy):
    a = np.column_stack([2 * xy[:, 0], 2 * xy[:, 1], np.ones(len(xy))])
    b = (xy ** 2).sum(1)
    sol, *_ = np.linalg.lstsq(a, b, rcond=None)
    cx, cy = sol[0], sol[1]
    r = float(np.sqrt(max(sol[2] + cx * cx + cy * cy, 0.0)))
    return np.array([cx, cy]), r


def _robust_circle(xy, r_expected, iters=4):
    c, r = _circle_fit(xy)
    for _ in range(iters):
        res = np.abs(np.linalg.norm(xy - c, axis=1) - r)
        keep = res < max(0.006, 2.5 * np.median(res))
        if keep.sum() < 10:
            break
        c, r = _circle_fit(xy[keep])
    return c, r


def _obb(center_xy, z_lo, z_hi, half_xy):
    return {"center": {"x": float(center_xy[0]), "y": float(center_xy[1]), "z": float(0.5 * (z_lo + z_hi))},
            "extent": {"x": float(half_xy), "y": float(half_xy), "z": float(0.5 * (z_hi - z_lo))},
            "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0}}


def run(ctx: NodeContext, observation: dict, camera_names: list = ("agentview",),
        surface_z: float = -0.012, min_bowls: int = 2,
        distractor_station: list = (0.48, 0.32), station_radius: float = 0.04,
        ramekin_station: list = (0.46, 0.20), stack_top: float = 9.0,
        station_penalty: float = 1.0) -> Output:
    cams = observation["cameras"]
    if isinstance(cams, dict):
        cams = list(cams.values())
    ws, vs, rs = [], [], []
    for name in camera_names:
        frame = next(c for c in cams if c.get("name") == name)
        w_, v_ = _world(frame)
        ws.append(w_.reshape(1, -1, 3)); vs.append(v_.reshape(1, -1))
        rs.append(np.asarray(frame["rgb"]).reshape(1, -1, 3))
    # all cameras' pixels side by side as one (1, N) "image"; the grid does the grouping
    world, valid, rgb = np.concatenate(ws, 1), np.concatenate(vs, 1), np.concatenate(rs, 1)
    first = next(c for c in cams if c.get("name") == camera_names[0])
    h0, w0 = np.asarray(first["depth"]).shape[:2]

    def first_mask(mm):
        return mm[0, : h0 * w0].reshape(h0, w0)

    # Table plane: the dominant height near the stated surface.
    zs = world[..., 2][valid]
    near = zs[np.abs(zs - surface_z) < 0.03]
    table_z = float(np.median(near)) if len(near) > 500 else float(surface_z)
    height = np.where(valid, world[..., 2] - table_z, np.nan)

    # Work volume: in front of the robot, on the table, below the hand.
    x, y = world[..., 0], world[..., 1]
    work = valid & (x > 0.25) & (x < 1.05) & (np.abs(y) < 0.75)
    objmask = work & (height > 0.004) & (height < 0.20)

    # Top-down occupancy grid.
    x0, y0 = 0.25, -0.75
    nx, ny = int(0.8 / GRID), int(1.5 / GRID)

    def grid_of(m):
        g = np.zeros((nx, ny), bool)
        ix = ((x[m] - x0) / GRID).astype(int)
        iy = ((y[m] - y0) / GRID).astype(int)
        ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        g[ix[ok], iy[ok]] = True
        return g

    def cells(m):
        ix = ((x - x0) / GRID).astype(int)
        iy = ((y - y0) / GRID).astype(int)
        return ix, iy

    ixp, iyp = cells(objmask)

    # ---- bowls: points 20..70 mm above the table (above the plate rim) ----
    bowl_pts = objmask & (height > 0.022) & (height < 0.075)
    g = binary_closing(grid_of(bowl_pts), iterations=1)
    lab, n = label(g, np.ones((3, 3), bool))
    pix_lab = np.zeros_like(height, dtype=int)
    inb = (ixp >= 0) & (ixp < nx) & (iyp >= 0) & (iyp < ny) & bowl_pts
    pix_lab[inb] = lab[ixp[inb], iyp[inb]]
    bowls = []
    others = []
    for i in range(1, n + 1):
        m = pix_lab == i
        if m.sum() < 60:
            continue
        P = world[m]
        H = height[m]
        top = float(np.percentile(H, 98))
        ext = P[:, :2].max(0) - P[:, :2].min(0)
        # Rim points: within 12 mm of the blob top.
        rim_sel = H > top - 0.012
        rim = P[rim_sel][:, :2]
        rim_h = H[rim_sel]
        k_split = 1
        if max(ext) > 0.16:          # two bowls touching in the grid
            k_split = 2
        groups = [np.arange(len(rim))]
        if k_split == 2 and len(rim) > 40:
            # 2-means on the rim points along the long axis.
            c0 = rim.mean(0)
            u, s, vt = np.linalg.svd(rim - c0, full_matrices=False)
            proj = (rim - c0) @ vt[0]
            lab2 = proj > 0
            for _ in range(10):
                ca, cb = rim[lab2].mean(0), rim[~lab2].mean(0)
                lab2 = np.linalg.norm(rim - ca, axis=1) < np.linalg.norm(rim - cb, axis=1)
            groups = [np.nonzero(lab2)[0], np.nonzero(~lab2)[0]]
            # re-derive each group's own top from all of the blob's points near it
            pass
        fits = []
        for gi in groups:
            if len(gi) < 25:
                continue
            fits.append(_robust_circle(rim[gi], BOWL_R))
        if not fits:
            continue
        # every blob point belongs to the nearest fitted circle; each part gets its own top
        dist = np.stack([np.abs(np.linalg.norm(P[:, :2] - c, axis=1) - min(r, 0.06)) for c, r in fits], axis=1)
        owner = np.argmin(dist, axis=1)
        for j, (c, r) in enumerate(fits):
            mine = owner == j
            gtop = float(np.percentile(H[mine], 98)) if mine.sum() > 20 else top
            # rim height read on the fitted rim circle itself (a neighbour merged
            # into the blob cannot lift it): the ramekin's rim stands ~43 mm, a bowl's ~51 mm
            on_ring = mine & (np.abs(np.linalg.norm(P[:, :2] - c, axis=1) - r) < 0.005)
            if on_ring.sum() > 20:
                gtop = min(gtop, float(np.percentile(H[on_ring], 90)))
            col = rgb[m][mine].mean(0) if mine.any() else rgb[m].mean(0)
            desc = {"center": c, "r": r, "top": gtop, "n": int(mine.sum()), "ext": ext.tolist(),
                    "rgb": col.tolist()}
            # the patterned grey bowl reads mid-grey; the dark cabinet and stove do not
            bright = float(np.mean(col))
            if 0.047 <= gtop <= 0.085 and 0.033 <= r < 0.044 and 75.0 <= bright <= 150.0 and on_ring.sum() > 20:
                # a partial arc (bowl at the edge of a view) under-fits the radius: refit the
                # centre at the bowl's known rim radius from the arc's own points
                arc = P[mine & (H > gtop - 0.012)][:, :2]
                c_fix = c.copy()
                for _ in range(20):
                    d = arc - c_fix
                    n_ = np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
                    c_fix = (arc - d / n_ * 0.050).mean(0)   # fixed-radius circle fixed point
                desc["center"], desc["r"], desc["partial"] = c_fix, 0.050, True
                bowls.append(desc)
                continue
            if 0.047 <= gtop <= 0.085 and 0.044 <= r <= 0.064 and 75.0 <= bright <= 150.0:
                bowls.append(desc)
            else:
                others.append(desc)

    # ---- plate: flat footprint 4..28 mm tall, 110..170 mm across ----
    flat = objmask & (height < 0.028)
    g2 = grid_of(flat)
    # remove cells under bowls
    g2 &= ~binary_dilation(g, iterations=2)
    lab_f, nf = label(binary_closing(g2, iterations=2), np.ones((3, 3), bool))
    plates = []
    for i in range(1, nf + 1):
        cc = np.argwhere(lab_f == i)
        if len(cc) < 150:
            continue
        xy = (cc + 0.5) * GRID + np.array([x0, y0])
        ext = xy.max(0) - xy.min(0)
        if not (0.07 <= ext.min()):
            continue
        if ext.max() > 0.19:
            # merged with a neighbour (the flat cookie box): find the plate's
            # raised rim ring in it by a fixed-radius-band RANSAC circle
            inb_ = flat & (height > 0.009)
            ixs, iys = ((x[inb_] - x0) / GRID).astype(int), ((y[inb_] - y0) / GRID).astype(int)
            okk = (ixs >= 0) & (ixs < nx) & (iys >= 0) & (iys < ny)
            selr = np.zeros(inb_.sum(), bool)
            selr[okk] = lab_f[ixs[okk], iys[okk]] == i
            rimxy = world[inb_][selr][:, :2]
            if len(rimxy) > 2000:
                rimxy = rimxy[np.linspace(0, len(rimxy) - 1, 2000).astype(int)]
            best_c, best_n = None, 0
            rng = np.random.default_rng(0)
            for _ in range(300):
                if len(rimxy) < 3:
                    break
                tri = rimxy[rng.choice(len(rimxy), 3, replace=False)]
                try:
                    c3, r3 = _circle_fit(tri)
                except Exception:  # noqa: BLE001
                    continue
                if not (0.055 <= r3 <= 0.075):
                    continue
                nin = int((np.abs(np.linalg.norm(rimxy - c3, axis=1) - r3) < 0.004).sum())
                if nin > best_n:
                    best_c, best_n = c3, nin
            if best_c is None or best_n < 150:
                continue
            c, r = _robust_circle(rimxy[np.linalg.norm(rimxy - best_c, axis=1) < 0.08], 0.065)
            plates.append({"center": c, "r": r, "n": int(best_n), "ext": ext.tolist(), "top": 0.016, "rgb": []})
            continue
        # rim of the plate (raised edge) for the centre
        inpl = flat & (np.abs(x - xy[:, 0].mean()) < 0.1) & (np.abs(y - xy[:, 1].mean()) < 0.1)
        ixs, iys = ((x[inpl] - x0) / GRID).astype(int), ((y[inpl] - y0) / GRID).astype(int)
        okk = (ixs >= 0) & (ixs < nx) & (iys >= 0) & (iys < ny)
        sel = np.zeros(inpl.sum(), bool)
        sel[okk] = lab_f[ixs[okk], iys[okk]] == i
        P = world[inpl][sel]
        H = height[inpl][sel]
        rim = P[H > 0.010][:, :2]
        c = xy.mean(0)
        r = float(0.25 * (ext[0] + ext[1]))
        if len(rim) > 40:
            c2, r2 = _robust_circle(rim, 0.065)
            if 0.045 < r2 < 0.085 and np.linalg.norm(c2 - c) < 0.04:
                c, r = c2, r2
        plates.append({"center": c, "r": r, "n": int(len(cc)), "ext": ext.tolist(),
                       "top": float(np.percentile(H, 98)) if len(H) else 0.0,
                       "rgb": rgb[inpl][sel].mean(0).tolist() if sel.any() else []})

    summary = {"table_z": table_z,
               "bowls": [{"c": b["center"].round(4).tolist(), "r": round(b["r"], 4), "top": round(b["top"], 4),
                          "n": b["n"], "rgb": np.round(b["rgb"]).tolist()} for b in bowls],
               "plates": [{"c": p["center"].round(4).tolist(), "r": round(p["r"], 4), "n": p["n"],
                           "ext": np.round(p["ext"], 3).tolist()} for p in plates],
               "others": [{"c": o["center"].round(4).tolist(), "r": round(o["r"], 4), "top": round(o["top"], 4)}
                          for o in others]}
    log.info("locate", extra={"data": summary})
    if not plates:
        raise RuntimeError(f"NOT_FOUND plate: {summary}")
    n_eff = len(bowls) + sum(1 for b in bowls if b["top"] >= stack_top)
    if n_eff < int(min_bowls):
        raise RuntimeError(f"NOT_FOUND: {len(bowls)} bowl(s) in view of {list(camera_names)}, need {min_bowls}: {summary}")
    plate = max(plates, key=lambda p: p["n"])
    pc = plate["center"]
    st = np.asarray(distractor_station, dtype=float)

    def score(b):
        # "next to the plate": nearest the plate. The reset can throw the target
        # bowl far from the plate (placement collisions), so the other bowl's
        # measured reset station (briefing: +-1.5 cm) is excluded first.
        d = float(np.linalg.norm(b["center"] - pc))
        # at the other bowl's station a rim far above a bowl's 51 mm means a bowl
        # stacked on it - that upper bowl is the displaced target, not the distractor
        if np.linalg.norm(b["center"] - st) < station_radius and b["top"] < stack_top:
            d += station_penalty
        # the ramekin (fixed station, briefing) is bowl-like; never the target
        if np.linalg.norm(b["center"] - np.asarray(ramekin_station, dtype=float)) < station_radius:
            d += 2.0 * station_penalty
        return d
    bowl = min(bowls, key=score)
    if score(bowl) >= station_penalty:
        # every bowl-like thing in view sits at another object's station: the
        # target bowl is not on the table in view - do not demonstrate the wrong bowl
        raise RuntimeError(f"NOT_FOUND: target bowl not in view of {list(camera_names)} "
                           f"(only station objects): {summary}")

    bc = bowl["center"]
    bmask = objmask & (np.hypot(x - bc[0], y - bc[1]) < 0.06) & (height > 0.004)
    pmask = objmask & (np.hypot(x - pc[0], y - pc[1]) < plate["r"] + 0.01) & (height < 0.028)
    cloud_pts = world[bmask].astype(np.float32)
    # Obstacles for grasp-side choice: every bowl-height point not on the chosen bowl.
    obst = objmask & (height > 0.015) & ~(np.hypot(x - bc[0], y - bc[1]) < 0.065)
    op = world[obst][:, :2]
    op = op[np.hypot(op[:, 0] - bc[0], op[:, 1] - bc[1]) < 0.20]
    if len(op) > 600:
        op = op[np.linspace(0, len(op) - 1, 600).astype(int)]
    return {
        "route": "found",
        "bowl_obb": _obb(bc, table_z, table_z + bowl["top"], bowl["r"]),
        "bowl_mask": first_mask(bmask),
        "bowl_cloud": {"points": cloud_pts},
        "plate_obb": _obb(pc, table_z, table_z + max(plate["top"], 0.016), plate["r"]),
        "plate_mask": first_mask(pmask),
        "obstacles": {"points": np.column_stack([op, np.zeros(len(op))]).astype(np.float32)},
        "table_z": table_z,
        "n_bowls": len(bowls),
        "stacked": bool(np.linalg.norm(bc - st) < station_radius and bowl["top"] >= stack_top),
        "evidence": f"bowl at {bc.round(3).tolist()} r={bowl['r']:.3f}; plate at {pc.round(3).tolist()} r={plate['r']:.3f}; "
                    f"{len(bowls)} bowl candidates, {len(plates)} plate candidates",
    }
