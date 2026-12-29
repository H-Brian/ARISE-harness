"""Perceive the bowls from the head camera (height above the fitted table, rim circles by RANSAC; no colour,
no prompt) and plan the next rim grasp-and-nest move: which bowl is the base (or the existing stack), which loose
bowl goes next, which arm moves it, and every pose of the move (pregrasp, grasp, lift, carry, place, retreat).

Rim grasp: the jaws straddle the bowl wall with the closing axis radial, the arm's wrist in its natural roll (closing
axis across the arm's reach direction), the fingers tilted inward by the wall slope so the pads lie along the wall,
and pitched forward along the rim tangent for reach. At the place the hand turns about the vertical only (bowls are
round), so the bowl keeps its attitude in the hand. Each candidate is checked with the arm's IK."""
import logging
import time
from typing import Any, TypedDict

import numpy as np
from scipy.spatial.transform import Rotation

TABLE_Z = 0.74


def pose_matrix(pose):
    if hasattr(pose, "shape"):
        return np.asarray(pose, dtype=np.float64)
    rot, pos = pose["rotation"], pose["position"]
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]]).as_matrix()
    m[:3, 3] = [pos["x"], pos["y"], pos["z"]]
    return m


def camera(observation, name):
    cams = observation.get("cameras") or []
    if isinstance(cams, dict):
        cams = [dict(v, name=k) if "name" not in v else v for k, v in cams.items()]
    return next((c for c in cams if c.get("name") == name), None)


def world_points(cam):
    depth = np.asarray(cam["depth"], dtype=np.float64)
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0.05) & (depth < 3.0)
    z = np.where(valid, depth, 0.0)
    pc = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], axis=-1)
    m = np.asarray(cam["pose_mat"], dtype=np.float64) if cam.get("pose_mat") is not None else pose_matrix(cam["pose"])
    return pc @ m[:3, :3].T + m[:3, 3], valid


def fit_table(world, valid, roi):
    """Table height: the dominant height peak of points inside the table ROI."""
    x, y, z = world[..., 0], world[..., 1], world[..., 2]
    sel = valid & (x > roi[0]) & (x < roi[1]) & (y > roi[2]) & (y < roi[3]) & (z > 0.6) & (z < 0.9)
    zs = z[sel]
    if zs.size < 500:
        return TABLE_Z
    hist, edges = np.histogram(zs, bins=np.arange(0.6, 0.9, 0.002))
    i = int(np.argmax(hist))
    near = zs[np.abs(zs - 0.5 * (edges[i] + edges[i + 1])) < 0.004]
    return float(np.median(near))


def _circle_lsq(p):
    a = np.column_stack([2 * p[:, 0], 2 * p[:, 1], np.ones(len(p))])
    b = (p ** 2).sum(1)
    sol, *_ = np.linalg.lstsq(a, b, rcond=None)
    c = sol[:2]
    r = float(np.sqrt(max(sol[2] + c @ c, 1e-9)))
    return c, r


def find_circles(pts, n_max=3, r_range=(0.045, 0.09), tol=0.006, iters=1500, min_inliers=40, seed=0):
    """Sequential RANSAC circle extraction on XY rim points. Returns list of (center, radius, inlier_idx)."""
    rng = np.random.default_rng(seed)
    remaining = np.arange(len(pts))
    out = []
    for _ in range(n_max):
        if remaining.size < min_inliers:
            break
        p = pts[remaining]
        best, best_n = None, 0
        for _ in range(iters):
            ids = rng.choice(len(p), 3, replace=False)
            a, b, c = p[ids]
            d = 2 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
            if abs(d) < 1e-9:
                continue
            ux = ((a @ a) * (b[1] - c[1]) + (b @ b) * (c[1] - a[1]) + (c @ c) * (a[1] - b[1])) / d
            uy = ((a @ a) * (c[0] - b[0]) + (b @ b) * (a[0] - c[0]) + (c @ c) * (b[0] - a[0])) / d
            r = np.hypot(a[0] - ux, a[1] - uy)
            if not r_range[0] <= r <= r_range[1]:
                continue
            res = np.abs(np.hypot(p[:, 0] - ux, p[:, 1] - uy) - r)
            n = int((res < tol).sum())
            if n > best_n:
                best_n, best = n, (np.array([ux, uy]), r)
        if best is None or best_n < min_inliers:
            break
        c, r = best
        inl = np.abs(np.hypot(p[:, 0] - c[0], p[:, 1] - c[1]) - r) < tol
        for _ in range(3):
            c, r = _circle_lsq(p[inl])
            inl = np.abs(np.hypot(p[:, 0] - c[0], p[:, 1] - c[1]) - r) < tol
        # angular coverage of the inliers (a real rim is seen over most of its circumference)
        ang = np.arctan2(p[inl, 1] - c[1], p[inl, 0] - c[0])
        cover = len(np.unique(np.floor((ang + np.pi) / (2 * np.pi) * 36))) / 36.0
        out.append((c, float(r), remaining[inl], float(cover)))
        # remove everything within the bowl's disc (rim and inside) to avoid re-detecting it
        disc = np.hypot(p[:, 0] - c[0], p[:, 1] - c[1]) < r + 0.012
        remaining = remaining[~disc]
    return out


def detect_bowls(cam, roi=(-0.62, 0.62, -0.36, 0.26), n_max=3, min_h=0.02, max_h=0.12):
    world, valid = world_points(cam)
    table_z = fit_table(world, valid, roi)
    x, y, z = world[..., 0], world[..., 1], world[..., 2]
    inroi = valid & (x > roi[0]) & (x < roi[1]) & (y > roi[2]) & (y < roi[3])
    h = z - table_z
    band = inroi & (h > min_h) & (h < max_h)
    pts = world[band]
    if len(pts) < 50:
        return table_z, [], {"n_band": int(len(pts))}
    # rim points: the top few mm of each local structure. Use a local-max height filter on a coarse XY grid.
    g = 0.01
    keys = np.floor(pts[:, :2] / g).astype(int)
    order = np.lexsort((keys[:, 1], keys[:, 0]))
    from collections import defaultdict
    cellmax = defaultdict(float)
    for (i, j), zz in zip(map(tuple, keys), pts[:, 2]):
        if zz > cellmax[(i, j)]:
            cellmax[(i, j)] = zz
    # neighbourhood max (5x5 cells = 5 cm) -> rim points are those within 6 mm of the local max
    nb = {}
    for (i, j) in cellmax:
        nb[(i, j)] = max(cellmax.get((i + a, j + b), 0.0) for a in (-2, -1, 0, 1, 2) for b in (-2, -1, 0, 1, 2))
    loc = np.array([nb[(i, j)] for (i, j) in map(tuple, keys)])
    rim = pts[pts[:, 2] > loc - 0.006]
    hi = float(np.percentile(rim[:, 2], 90))
    circles = find_circles(rim[:, :2], n_max=n_max)
    bowls = []
    for c, r, idx, cover in circles:
        rz = rim[idx, 2]
        bowls.append({"center": [float(c[0]), float(c[1])], "radius": float(r),
                      "rim_z": float(np.percentile(rz, 70)), "n": int(len(idx)), "cover": cover})
    return table_z, bowls, {"n_band": int(len(pts)), "n_rim": int(len(rim)), "rim_hi": float(hi)}

log = logging.getLogger(__name__)

TIP_M = 0.160          # link6 origin -> jaw centre point used for the rim (fingertip ~0.165)
GRIP_DEPTH_M = 0.028   # jaw point this far below the rim
WALL_TILT_DEG = 20.0   # pads tilted inward to follow the bowl wall
PREGRASP_UP_M = 0.10
LIFT_UP_M = 0.13       # held bowl lifted this far
RELEASE_ABOVE_M = 0.03 # held rim this far above the stack rim at release
RETREAT_UP_M = 0.07
PITCHES_DEG = (30.0, 15.0, 45.0, 0.0, 60.0)
RELAY_REACH_M = 0.58   # a direct move whose grasp or place point lies farther than this from its arm goes via the middle
ARM_BASES = {0: np.array([-0.3, -0.45]), 1: np.array([0.3, -0.45])}
Z = np.array([0.0, 0.0, 1.0])


class Output(TypedDict):
    route: str
    arm_id: int
    pregrasp: dict
    grasp: dict
    lift: dict
    carry: dict
    place: dict
    retreat: dict
    base_center: dict
    n_bowls: int
    evidence: str


def _h(v):
    return np.array([v[0], v[1], 0.0])


def _unit(v):
    return v / np.linalg.norm(v)


def _quat(xe, ye):
    m = np.column_stack([xe, ye, np.cross(xe, ye)])
    q = Rotation.from_matrix(m).as_quat()
    return {"w": float(q[3]), "x": float(q[0]), "y": float(q[1]), "z": float(q[2])}


def _pose(p, q):
    return {"position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])}, "rotation": dict(q)}


def hand_axes(u, f, beta_deg, gamma_deg):
    """u: radial outward unit (3D horizontal); f: arm reach direction (3D horizontal).
    Returns (x_ee, y_ee) for a rim grasp: pads tilted inward by gamma, pitched along the tangent by beta."""
    g, b = np.deg2rad(gamma_deg), np.deg2rad(beta_deg)
    d0 = -Z
    x1 = np.cos(g) * d0 - np.sin(g) * u
    y1 = np.cos(g) * u + np.sin(g) * d0
    t = np.cross(Z, u)
    if t @ f < 0:
        t = -t
    xe = _unit(np.cos(b) * x1 + np.sin(b) * t)
    left = np.cross(Z, f)          # natural closing direction for this reach
    ye = y1 if y1 @ left >= 0 else -y1
    ye = _unit(ye - (ye @ xe) * xe)
    return xe, ye


IK_TIMES = []


def _ik_ok(ctx, pose, arm_id):
    t = time.time()
    try:
        r = ctx.tool("robot.solve_ik", pose=pose, arm_id=int(arm_id))
    except Exception as e:  # noqa: BLE001
        IK_TIMES.append(time.time() - t)
        return False, str(e)[:120]
    IK_TIMES.append(time.time() - t)
    if not isinstance(r, dict) or not r.get("reachable", False) or r.get("joints") is None:
        return False, "unreachable"
    return True, ""


def plan_for(b, base, arm, side, beta, gamma, turn_frac=1.0):
    c = np.array([b["center"][0], b["center"][1], 0.0]); r = float(b["radius"])
    bc = np.array([base["center"][0], base["center"][1], 0.0])
    ab = np.array([ARM_BASES[arm][0], ARM_BASES[arm][1], 0.0])
    fc = _unit(c - ab)
    u = _unit(side * np.cross(Z, fc))           # radial direction of the grasp point, across the reach
    dgr = GRIP_DEPTH_M
    r_in = r - dgr * np.tan(np.deg2rad(gamma)) - 0.002
    g = c + r_in * u
    f = _unit(_h(g - ab))
    xe, ye = hand_axes(u, f, beta, gamma)
    q = _quat(xe, ye)
    tip_g = g + Z * (b["rim_z"] - dgr)
    l6_g = tip_g - TIP_M * xe
    # place: turn the hand about the vertical so its reach stays natural; bowl offset turns with it
    u_p = u.copy()
    for _ in range(3):
        gp = bc + r_in * u_p
        fp = _unit(_h(gp - ab))
        u_new = _unit(side * np.cross(Z, fp))
        if np.linalg.norm(u_new - u_p) < 1e-4:
            break
        u_p = u_new
    psi = (np.arctan2(u_p[1], u_p[0]) - np.arctan2(u[1], u[0]) + np.pi) % (2 * np.pi) - np.pi
    psi *= float(turn_frac)                     # smaller turns keep the bowl steadier in the jaws
    u_p = Rotation.from_euler("z", psi).apply(u)
    gp = bc + r_in * u_p
    Rz = Rotation.from_euler("z", psi)
    xp, yp = Rz.apply(xe), Rz.apply(ye)
    qp = _quat(xp, yp)
    rise = base["rim_z"] + RELEASE_ABOVE_M - b["rim_z"]
    tip_p = gp + Z * (b["rim_z"] - dgr + rise)
    l6_p = tip_p - TIP_M * xp
    lift_z = l6_g[2] + LIFT_UP_M
    carry_z = max(lift_z, l6_p[2] + 0.10)
    poses = {
        "pregrasp": _pose(l6_g + Z * PREGRASP_UP_M, q),
        "grasp": _pose(l6_g, q),
        "lift": _pose([l6_g[0], l6_g[1], carry_z], q),
        "carry": _pose([l6_p[0], l6_p[1], carry_z], qp),
        "place": _pose(l6_p, qp),
        "retreat": _pose(l6_p + Z * RETREAT_UP_M, qp),
    }
    return poses, {"u": u, "g": g, "gp": gp, "psi_deg": float(np.degrees(psi))}


def _feasible(ctx, b, base, arm, side, others, n_ik):
    """First (turn, pitch) for which every pose of this move passes IK - natural wrist at the place first - or None."""
    for turn_frac in (1.0, 0.5, 0.0):
        for beta in PITCHES_DEG:
            poses, geo = plan_for(b, base, arm, side, beta, WALL_TILT_DEG, turn_frac)
            # the outer jaw and the hand body beside it must stay clear of every neighbouring rim
            for reach, margin in ((0.05, 0.015), (0.08, 0.02)):
                pt = geo["g"][:2] + reach * geo["u"][:2]
                if min(np.linalg.norm(pt - np.array(o["center"])) - o["radius"] for o in others) < margin:
                    return None
            ok_all = True
            for key in ("grasp", "place", "carry", "lift", "pregrasp"):
                n_ik[0] += 1
                ok, _ = _ik_ok(ctx, poses[key], arm)
                if not ok:
                    ok_all = False
                    break
            if ok_all:
                return beta, poses, geo
    return None


def _arm_for(b):
    return 0 if b["center"][0] < 0.0 else 1


def _options(ctx, bowls, bi, n_ik):
    """Every feasible (bowl, arm, side) move onto base index bi, preferred ones first."""
    base = bowls[bi]
    loose = [b for i, b in enumerate(bowls) if i != bi]
    loose.sort(key=lambda b: np.linalg.norm(np.array(b["center"]) - ARM_BASES[_arm_for(b)]))
    opts = []
    for b in loose:
        others = [o for o in bowls if o is not b]
        for arm in (_arm_for(b), 1 - _arm_for(b)):
            for side in (1.0, -1.0):
                f = _feasible(ctx, b, base, arm, side, others, n_ik)
                if f is not None:
                    opts.append({"bowl": b, "arm": arm, "side": side, "beta": f[0], "poses": f[1], "geo": f[2],
                                 "preferred": arm == _arm_for(b)})
    return opts


def _relay(ctx, b, base, bowls, n_ik, direct_reach):
    """A free table spot near the middle that the bowl's own arm can set it down on and from which the other
    arm reaches the stack with less total reach than the direct move. Returns the own-arm move or None."""
    arm = _arm_for(b)
    other = 1 - arm
    ab, ao = ARM_BASES[arm], ARM_BASES[other]
    bc = np.array(base["center"])
    r = float(b["radius"])
    others = [o for o in bowls if o is not b]
    spots = []
    sgn = 1.0 if bc[0] >= 0 else -1.0          # set it down on the stack's side so the stack's own arm finishes
    for ax in np.arange(0.03, 0.131, 0.025):
        for y in np.arange(-0.24, 0.061, 0.03):
            t = np.array([sgn * ax, y])
            if min(np.linalg.norm(t - np.array(o["center"])) - o["radius"] for o in others) < r + 0.06:
                continue
            leg2 = 2 * np.linalg.norm(t - ao) + np.linalg.norm(bc - ao) - np.linalg.norm(t - ao)
            if leg2 > direct_reach - 0.1:
                continue
            score = np.linalg.norm(t - ab) + np.linalg.norm(t - ao) + np.linalg.norm(bc - ao)
            spots.append((score, t))
    spots.sort(key=lambda s_: s_[0])
    for _, t in spots[:6]:
        pseudo = {"center": [float(t[0]), float(t[1])], "radius": r, "rim_z": b["rim_z"] - RELEASE_ABOVE_M + 0.015}
        for side in (1.0, -1.0):
            f = _feasible(ctx, b, pseudo, arm, side, others, n_ik)
            if f is not None:
                return {"arm": arm, "spot": t, "poses": f[1]}
    return None


def run(ctx, observation: Any, attempt: int = 1, base_hint: Any = None, allow_relay: bool = True) -> Output:
    t0 = time.time()
    cam = camera(observation, "cam_head")
    table_z, bowls, dbg = detect_bowls(cam)
    log.info("bowls", extra={"data": {"table_z": table_z, "bowls": bowls, "dbg": dbg}})
    if len(bowls) < 2:
        raise RuntimeError(f"attempt {attempt}: found {len(bowls)} bowl rim circle(s), need >= 2: {bowls}")
    cs = np.array([b["center"] for b in bowls])
    rims = np.array([b["rim_z"] for b in bowls])
    n_ik = [0]
    if len(bowls) == 2 or rims.max() - rims.min() > 0.007:
        bases = [int(np.argmax(rims))]          # a stack already exists (two rims left): the higher rim is the base
    else:
        cost = [sum(np.linalg.norm(cs[i] - cs[j]) for j in range(len(cs)) if j != i) + 0.5 * abs(cs[i][0])
                for i in range(len(cs))]
        bases = [int(i) for i in np.argsort(cost)]
    def reach(o):
        ab = ARM_BASES[o["arm"]]
        return float(np.linalg.norm(o["geo"]["g"][:2] - ab) + np.linalg.norm(o["geo"]["gp"][:2] - ab))
    chosen, best = None, None
    for bi in bases:
        opts = _options(ctx, bowls, bi, n_ik)
        loose_ids = [id(b) for i, b in enumerate(bowls) if i != bi]
        def pen(o):   # a placement across onto the other arm's side will be relayed (+1 leg)
            return 0.35 if (o["arm"] != _arm_for(bowls[bi]) and abs(bowls[bi]["center"][0]) > 0.08) else 0.0
        per = {k: min((reach(o) + pen(o) for o in opts if id(o["bowl"]) == k), default=None) for k in loose_ids}
        if any(v is None for v in per.values()):
            continue
        cost = sum(per.values()) + 0.6 * abs(bowls[bi]["center"][0])   # keep the stack reachable by both arms
        log.info("base_option", extra={"data": {"base": bowls[bi]["center"], "reach_cost": cost, "n_opts": len(opts)}})
        if best is None or cost < best:
            best, chosen = cost, (bi, sorted(opts, key=lambda o: (not o["preferred"], reach(o))))
    if chosen is None and allow_relay:
        cand = [int(np.argmax(rims))] if len(bowls) == 2 else bases
        for bi in cand:
            for k, b in enumerate(bowls):
                if k == bi:
                    continue
                relay = _relay(ctx, b, bowls[bi], bowls, n_ik, 9.9)
                if relay is not None:
                    bc = bowls[bi]["center"]
                    ev = (f"attempt {attempt}: no direct move set reaches base ({bc[0]:.3f},{bc[1]:.3f}); relaying bowl "
                          f"({b['center'][0]:.3f},{b['center'][1]:.3f}) with arm {relay['arm']} to "
                          f"({relay['spot'][0]:.3f},{relay['spot'][1]:.3f})")
                    log.info("plan", extra={"data": {"evidence": ev}})
                    return {"route": "relay", "arm_id": int(relay["arm"]), **relay["poses"],
                            "base_center": {"x": float(bc[0]), "y": float(bc[1]), "z": float(bowls[bi]["rim_z"])},
                            "n_bowls": len(bowls), "evidence": ev}
    if chosen is None:
        raise RuntimeError(f"attempt {attempt}: no base with a reachable move for every loose bowl after {n_ik[0]} IK; bowls {bowls}")
    bi, opts = chosen
    base = bowls[bi]
    # stateless retry diversification: moves expected so far vs attempts used
    done = 3 - len(bowls)
    failures = max(0, (int(attempt) - 1) - done)
    o = opts[failures % len(opts)]
    b, c, bc = o["bowl"], o["bowl"]["center"], base["center"]
    cross = o["arm"] != _arm_for(base) and abs(bc[0]) > 0.08    # placing across onto the other arm's side
    ab_o = ARM_BASES[o["arm"]]
    far = max(np.linalg.norm(o["geo"]["g"][:2] - ab_o), np.linalg.norm(o["geo"]["gp"][:2] - ab_o))
    if allow_relay and (far > RELAY_REACH_M or cross):
        relay = _relay(ctx, b, base, bowls, n_ik, reach(o))
        if relay is not None:
            ev = (f"attempt {attempt}: direct move of bowl ({c[0]:.3f},{c[1]:.3f}) onto base ({bc[0]:.3f},{bc[1]:.3f}) "
                  f"reaches {far:.2f} m from arm {o['arm']} (cross-side: {cross}); relaying it with arm {relay['arm']} to the table at "
                  f"({relay['spot'][0]:.3f},{relay['spot'][1]:.3f}) first; {n_ik[0]} IK in {time.time() - t0:.1f}s")
            log.info("plan", extra={"data": {"evidence": ev}})
            return {"route": "relay", "arm_id": int(relay["arm"]), **relay["poses"],
                    "base_center": {"x": float(bc[0]), "y": float(bc[1]), "z": float(base["rim_z"])},
                    "n_bowls": len(bowls), "evidence": ev}
    ev = (f"attempt {attempt} ({failures} earlier failure(s)): {len(bowls)} rims, base ({bc[0]:.3f},{bc[1]:.3f}) rim "
          f"{base['rim_z']:.3f}; bowl ({c[0]:.3f},{c[1]:.3f}) r={b['radius']:.3f} by arm {o['arm']} side {o['side']:+.0f} "
          f"pitch {o['beta']:.0f} turn {o['geo']['psi_deg']:.0f} deg; option {failures % len(opts) + 1}/{len(opts)}; "
          f"{n_ik[0]} IK in {time.time() - t0:.1f}s")
    log.info("plan", extra={"data": {"evidence": ev}})
    return {"route": "move", "arm_id": int(o["arm"]), **o["poses"],
            "base_center": {"x": float(bc[0]), "y": float(bc[1]), "z": float(base["rim_z"])},
            "n_bowls": len(bowls), "evidence": ev}
