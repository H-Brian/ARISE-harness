"""Scene parse from the agentview RGB-D frame (vision only, no privileged state).

Heights above the fitted table plane separate the objects by their known shapes:
  * bowl rims stand ~51 mm above the table (outer rim radius ~53 mm);
  * a bowl stacked inside another bowl has its rim ~70-80 mm up;
  * the ramekin rim is ~42 mm up (radius ~44 mm);
  * the plate top is <= ~16 mm up (radius ~65-70 mm).
Each object is found by a circle Hough vote over the points in its height band.
The target is "the black bowl between the plate and the ramekin": the bowl whose
centre is closest to the plate-ramekin segment; a bowl stacked on another bowl
(its rim visible above every free-standing rim) is that bowl.
"""
import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)

# The second bowl's fixed spot beside the ramekin (scene layout, robot-base frame, metres).
HOME_LO = (0.425, 0.295)
HOME_HI = (0.505, 0.360)


class Output(TypedDict):
    target_xy: dict
    target_rim_h: float
    rim_profile: dict
    rim_plane: dict
    min_pad_h: float
    inverted: bool
    stacked: bool
    table_z: float
    plate_xy: dict
    ramekin_xy: dict
    other_bowl_xy: dict
    obstacles: dict
    evidence: dict


def _world(cam: dict[str, Any]) -> np.ndarray:
    dep = np.asarray(cam["depth"], dtype=np.float64)
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = dep.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    c = np.stack([(us - k[0, 2]) * dep / k[0, 0], (vs - k[1, 2]) * dep / k[1, 1], dep], -1)
    p = cam["pose"]
    rot = p["rotation"]
    m = Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]]).as_matrix()
    t = np.array([p["position"]["x"], p["position"]["y"], p["position"]["z"]])
    out = c @ m.T + t
    out[~(np.isfinite(dep) & (dep > 0))] = np.nan
    return out


def _hough(pts: np.ndarray, rmin: float, rmax: float, cell: float = 0.003):
    lo = pts.min(0) - rmax - 0.01
    hi = pts.max(0) + rmax + 0.01
    n = np.ceil((hi - lo) / cell).astype(int) + 1
    acc = np.zeros(n)
    ang = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    for r in np.linspace(rmin, rmax, 4):
        off = np.stack([np.cos(ang), np.sin(ang)], 1) * r
        c = (pts[:, None, :] + off[None]).reshape(-1, 2)
        ij = ((c - lo) / cell).astype(int)
        np.add.at(acc, (ij[:, 0], ij[:, 1]), 1)
    return gaussian_filter(acc, 1.5), lo, cell


def _peaks(acc, lo, cell, k: int, sep: float):
    acc = acc.copy()
    grid = np.indices(acc.shape).reshape(2, -1).T * cell + lo
    out = []
    for _ in range(k):
        i, j = np.unravel_index(np.argmax(acc), acc.shape)
        c = lo + np.array([i, j]) * cell
        out.append((c, float(acc[i, j])))
        flat = acc.reshape(-1)
        flat[np.linalg.norm(grid - c, axis=1) < sep] = 0
    return out


def _seg_dist(p, a, b):
    t = np.clip(np.dot(p - a, b - a) / max(np.dot(b - a, b - a), 1e-9), 0, 1)
    return float(np.linalg.norm(p - (a + t * (b - a))))


def run(ctx: NodeContext, observation: dict[str, Any], camera_name: str = "agentview",
        plate_prior: dict | None = None, prev_target: dict | None = None, _second_look: bool = False) -> Output:
    """With `plate_prior` (a retry after a missed place) the plate is not searched again -- the bowl
    now covers it -- and the target is the bowl nearest that plate."""
    cams = observation.get("cameras") or []
    cam = next((c for c in cams if c.get("name") == camera_name), None)
    if cam is None:
        raise RuntimeError(f"no camera {camera_name!r} in observation")
    W = _world(cam)
    valid = np.isfinite(W).all(-1)
    # table work volume (robot-base frame): clear of the arm's mount, the stove and the cabinet
    roi = valid & (W[..., 0] > 0.10) & (W[..., 0] < 0.95) & (W[..., 1] > -0.10) & (W[..., 1] < 0.55)
    zs = W[roi][:, 2]
    if zs.size < 1000:
        raise RuntimeError(f"too few depth points in the work volume: {zs.size}")
    table_z = float(np.median(zs[zs < np.percentile(zs, 40)]))
    h = W[..., 2] - table_z
    P = W[..., :2]

    # a bowl already standing on the plate (retry) has its rim ~7 mm higher
    rim_hi, stack_lo = (0.075, 0.080) if plate_prior is not None else (0.060, 0.062)
    rim = P[roi & (h > 0.042) & (h < rim_hi)]
    if len(rim) < 200:
        raise RuntimeError(f"no bowl rims seen: {len(rim)} rim-band points")
    acc, lo, cell = _hough(rim, 0.049, 0.056)
    bowls = _peaks(acc, lo, cell, 2, 0.08)
    bowls = [bowls[0]] + [b for b in bowls[1:] if b[1] >= 120.0]   # a weak second peak is not a bowl
    stack_pts = P[roi & (h > stack_lo) & (h < 0.12)]
    stacked = None
    if len(stack_pts) > 150:
        a2, l2, c2 = _hough(stack_pts, 0.045, 0.056)
        stacked = _peaks(a2, l2, c2, 1, 0.08)[0]
    bowl_c = [b[0] for b in bowls]

    elevated = [stacked[0]] if stacked else []

    rk = P[roi & (h > 0.028) & (h < 0.045)]
    for c in bowl_c + elevated:
        rk = rk[np.linalg.norm(rk - c, axis=1) > 0.065]
    ram, ram_v = None, 0.0
    if len(rk) >= 100:
        a3, l3, c3 = _hough(rk, 0.036, 0.045)
        ram, ram_v = _peaks(a3, l3, c3, 1, 0.08)[0]

    if plate_prior is not None:
        plate, plate_v = np.array([plate_prior["x"], plate_prior["y"]], float), -1.0
    else:
        pl = P[roi & (h > 0.004) & (h < 0.024)]
        keep = np.ones(len(pl), bool) if ram is None else np.linalg.norm(pl - ram, axis=1) > 0.06
        for c in bowl_c + elevated:
            keep &= np.linalg.norm(pl - c, axis=1) > 0.07
        pl = pl[keep]
        if len(pl) < 200:
            raise RuntimeError(f"plate not seen: {len(pl)} points")
        a4, l4, c4 = _hough(pl, 0.055, 0.07)
        plate, plate_v = _peaks(a4, l4, c4, 1, 0.08)[0]

    # Which bowl is "between the plate and the ramekin":
    #  1. a bowl resting on top of another object (rim far above a free bowl's) is it;
    #  2. else, the other bowl sits in its fixed home spot beside the ramekin (scene
    #     layout), so if exactly one bowl is in that spot the target is the other one;
    #  3. else the bowl closest to the plate-ramekin segment (or to the plate).
    in_home = [bool(HOME_LO[0] <= c[0] <= HOME_HI[0] and HOME_LO[1] <= c[1] <= HOME_HI[1]) for c in bowl_c]
    sd = [(_seg_dist(c, plate, ram) if ram is not None else float(np.linalg.norm(c - plate))) for c in bowl_c]
    if plate_prior is not None:
        cands = bowl_c + elevated
        dpl = [float(np.linalg.norm(c - plate)) for c in cands]
        if min(dpl) < 0.12 or prev_target is None:      # the bowl reached the plate area: fix that one
            i, rule = int(np.argmin(dpl)), "retry_near_plate"
        else:                                           # the grasp missed: the bowl is near where it was
            pt = np.array([prev_target["x"], prev_target["y"]])
            i, rule = int(np.argmin([np.linalg.norm(c - pt) for c in cands])), "retry_near_target"
        tgt = cands[i]
        rest = [c for k, c in enumerate(cands) if k != i]
        other = rest[0] if rest else tgt
        stacked = stacked if (stacked is not None and np.linalg.norm(stacked[0] - tgt) < 0.03) else None
        near = roi & (h > 0.03) & (h < 0.12) & (np.linalg.norm(P - tgt, axis=-1) < 0.06)
        rim_h = float(np.percentile(h[near], 97)) if near.sum() > 20 else 0.051
    elif stacked is not None:
        rule = "elevated"
        tgt = stacked[0]
        other = bowl_c[int(np.argmax([np.linalg.norm(c - tgt) for c in bowl_c]))]
        near = roi & (h > 0.062) & (h < 0.12) & (np.linalg.norm(P - tgt, axis=-1) < 0.065)
        rim_h = float(np.percentile(h[near], 97)) if near.sum() > 20 else 0.075
    else:
        nested = False
        if len(bowl_c) == 1:
            if in_home[0]:
                # Only one rim, in the second bowl's spot. A bowl seated low inside it shows as a rim a
                # little higher than a lone bowl's (51 mm) and a raised inside bottom; then it is the target.
                c1 = bowl_c[0]
                ring = roi & (h > 0.03) & (h < 0.075) & (np.linalg.norm(P - c1, axis=-1) < 0.06)
                top1 = float(np.percentile(h[ring], 98)) if ring.sum() > 20 else 0.0
                mid1 = roi & np.isfinite(h) & (np.linalg.norm(P - c1, axis=-1) < 0.02)
                cen1 = float(np.median(h[mid1])) if mid1.sum() > 20 else 0.0
                if top1 > 0.056 or cen1 > 0.015:
                    nested = True
                elif not _second_look:
                    # the target may still be rolling into view: wait and look once more
                    ctx.tool("robot.wait_steps", steps=12)
                    return run(ctx, ctx.tool("robot.get_observation"), camera_name, plate_prior, prev_target,
                               _second_look=True)
                else:
                    raise RuntimeError("only the bowl in the second bowl's spot is visible; the target bowl is not in view")
            rule, i = ("nested", 0) if nested else ("single", 0)
        elif sum(in_home) == 1:
            rule, i = "home", int(np.argmin(in_home))
        else:
            rule, i = "segment", int(np.argmin(sd))
        tgt, other = bowl_c[i], bowl_c[(1 - i) % len(bowl_c)]
        near = roi & (h > 0.03) & (h < 0.07) & (np.linalg.norm(P - tgt, axis=-1) < 0.06)
        rim_h = float(np.percentile(h[near], 97)) if near.sum() > 20 else 0.051
    if ram is None:
        ram = other

    # Upside-down bowl: its top is the small flat foot (a compact cap at the centre) instead of a
    # 53 mm rim ring. Re-centre on the cap and report it, so the grasp pinches across the dome.
    inverted = False
    near = roi & (h > 0.02) & (h < 0.075) & (np.linalg.norm(P - tgt, axis=-1) < 0.055)
    mid = roi & np.isfinite(h) & (np.linalg.norm(P - tgt, axis=-1) < 0.02)
    centre_h = float(np.median(h[mid])) if mid.sum() > 20 else 0.0
    # upright bowl: its inside bottom is ~7 mm up at the centre; an upturned dome is ~45 mm up there
    if stacked is None and centre_h > 0.035 and near.sum() > 50:
        top = float(np.percentile(h[near], 99))
        cap = P[near & (h > top - 0.006)]
        if len(cap) > 20:
            cc = np.median(cap, axis=0)
            spread = float(np.median(np.linalg.norm(cap - cc, axis=1)))
            if spread < 0.022:      # a rim ring has its top points ~45-50 mm from its centre
                inverted, tgt, rim_h = True, cc, top

    # Local rim top height every 10 deg around the target. A leaning bowl's rim is not
    # level, and a neighbour's rim (the bowl underneath) can show up in a sector, so the
    # per-sector tops are fitted by a plane that ignores sectors lying below it.
    band = roi & (h > 0.02) & (h < 0.14)
    bp, bh = P[band] - tgt, h[band]
    rr = np.linalg.norm(bp, axis=1)
    ann = (rr > 0.038) & (rr < 0.060)
    bp, bh = bp[ann], bh[ann]
    ang = np.degrees(np.arctan2(bp[:, 1], bp[:, 0])) % 360.0
    samp = []
    for deg in range(0, 360, 10):
        dd = np.abs((ang - deg + 180.0) % 360.0 - 180.0)
        sel = dd < 7.0
        if sel.sum() >= 5:
            t = np.radians(deg)
            samp.append((0.048 * np.cos(t), 0.048 * np.sin(t), float(np.percentile(bh[sel], 97))))
    samp = np.asarray(samp, float).reshape(-1, 3)
    coef = np.array([rim_h, 0.0, 0.0])
    if len(samp) >= 6:
        keep = np.ones(len(samp), bool)
        for _ in range(4):
            A = np.column_stack([np.ones(keep.sum()), samp[keep, 0], samp[keep, 1]])
            coef = np.linalg.lstsq(A, samp[keep, 2], rcond=None)[0]
            res = samp[:, 2] - (coef[0] + samp[:, :2] @ coef[1:])
            new_keep = res > -0.008
            if new_keep.sum() < 6 or np.array_equal(new_keep, keep):
                break
            keep = new_keep
    if inverted:   # the dome top (the foot) is level; no rim plane to fit
        coef = np.array([rim_h, 0.0, 0.0])
    rim_profile = []
    for deg in range(0, 360, 10):
        t = np.radians(deg)
        rim_profile.append(float(coef[0] + 0.048 * (np.cos(t) * coef[1] + np.sin(t) * coef[2])))
    rim_tilt_deg = float(np.degrees(np.arctan(np.linalg.norm(coef[1:]))))

    # obstacle summary (anything standing > 15 mm up, outside the target's rim), down-sampled
    obs_mask = roi & (h > 0.015) & (h < 0.25) & (np.linalg.norm(P - tgt, axis=-1) > 0.058)
    oxy = P[obs_mask]
    oh = h[obs_mask]
    if len(oxy):
        q = np.round(oxy / 0.006).astype(int)
        _, idx = np.unique(q, axis=0, return_index=True)
        oxy, oh = oxy[idx], oh[idx]
    obstacles = np.column_stack([oxy, oh]).astype(np.float64) if len(oxy) else np.zeros((0, 3))
    ev = {
        "bowls": [[float(c[0]), float(c[1]), v] for c, v in bowls],
        "stacked": None if stacked is None else [float(stacked[0][0]), float(stacked[0][1]), stacked[1]],
        "n_stack_pts": int(len(stack_pts)), "seg_dist": sd, "rule": rule, "inverted": inverted, "centre_h": centre_h, "in_home": in_home,
        "target": [float(tgt[0]), float(tgt[1])], "plate": [float(plate[0]), float(plate[1])],
        "ramekin": [float(ram[0]), float(ram[1])],
        "ramekin_votes": ram_v, "plate_votes": plate_v, "rim_h": rim_h, "table_z": table_z, "rim_profile": rim_profile, "rim_tilt_deg": rim_tilt_deg,
        "n_obstacles": int(len(obstacles)),
    }
    log.info("scene", extra={"data": ev})
    v3 = lambda a, z=0.0: {"x": float(a[0]), "y": float(a[1]), "z": float(z)}
    return {
        "target_xy": v3(tgt, table_z + rim_h), "target_rim_h": rim_h,
        # rows (heading_deg, local rim height above the table or -1 if unseen, 0)
        "rim_profile": {"points": np.array([[10.0 * i, v, 0.0] for i, v in enumerate(rim_profile)])},
        "stacked": stacked is not None, "table_z": table_z,
        "plate_xy": v3(plate, table_z), "ramekin_xy": v3(ram, table_z),
        "other_bowl_xy": v3(other, table_z),
        # obstacle "cloud": x, y and the height above the table (not world z) per point
        "obstacles": {"points": obstacles}, "evidence": ev,
        # rim top height above the table at the target centre (x) and its slope along world x (y), y (z)
        # a bowl nested in another bowl: the finger pads must stay above the lower bowl's rim
        "inverted": bool(inverted),
        "min_pad_h": float(0.064 if (stacked is not None and min(np.linalg.norm(c - tgt) for c in bowl_c) < 0.03)
                           else (0.059 if rule == "nested" else 0.0)),
        "rim_plane": {"x": float(coef[0]), "y": float(coef[1]), "z": float(coef[2])},
    }
