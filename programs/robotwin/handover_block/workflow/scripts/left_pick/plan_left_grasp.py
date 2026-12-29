"""Choose reachable side grasps of the standing block for the left arm.

The jaws must close across two opposite faces, so the approach heading is one of the block's face
normals (yaw + k * 90 deg), tilted down by a pitch about the jaw axis (the pads stay parallel to the
faces). The gripper centre goes ``below_top`` under the block's top, on the block's axis. Candidates
are checked with RoboTwin's planner (nothing moves) in order - the two face normals that suit the
left arm, a heading that puts the wrist far outboard of the shoulder last - and up to
``max_candidates`` whose stand-off and grasp poses both plan are returned for the reach node to try
in turn.
"""
from __future__ import annotations

import logging
import os
import sys
from typing import TypedDict

import numpy as np
from gap import NodeContext
from gap_core.types import OrientedBoundingBox

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
import hb_lib as hb  # noqa: E402

log = logging.getLogger(__name__)


class Output(TypedDict):
    candidates: list
    n_candidates: int


def _heading_order(yaw: float) -> list[float]:
    """Face normals ordered by how well they suit the left arm (pointing right/forward first)."""
    heads = [yaw + k * np.pi / 2 for k in range(4)]
    heads = [np.arctan2(np.sin(h), np.cos(h)) for h in heads]
    # prefer headings close to +40 deg (forward-right), the left arm's natural reach direction
    return sorted(heads, key=lambda h: abs(np.arctan2(np.sin(h - np.deg2rad(40)), np.cos(h - np.deg2rad(40)))))


def run(ctx: NodeContext, block_obb: OrientedBoundingBox, below_top: float = 0.03, standoff: float = 0.08,
        pitches: list = (0.0, 15.0, 30.0), max_outward: float = 0.12, max_candidates: int = 3) -> Output:
    c = hb.vec(block_obb["center"])
    R = hb.rot_of(block_obb["orientation"])
    yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    top = c[2] + float(block_obb["extent"]["z"])
    tcp_p = np.array([c[0], c[1], top - below_top])

    def tcp_pose(head, pitch):
        T = np.eye(4)
        T[:3, :3] = hb.approach_frame(head, pitch)
        T[:3, 3] = tcp_p
        return T

    heads = _heading_order(yaw)[:2]
    heads = sorted(heads, key=lambda h: hb.wrist_outward(tcp_pose(h, 0.0), 0) > max_outward)  # stable sort
    tried, cands = [], []
    for head in heads:
        for pitch in pitches:
            T_tcp = tcp_pose(head, pitch)
            T_pre = hb.ee_from_tcp(T_tcp, back=standoff)
            T_g = hb.ee_from_tcp(T_tcp)
            name = f"head{np.rad2deg(head):.0f}_pitch{pitch:.0f}"
            ok = hb.reachable(ctx, 0, T_pre) and hb.reachable(ctx, 0, T_g)
            tried.append([name, round(hb.wrist_outward(T_tcp, 0), 3), ok])
            if ok:
                cands.append({"name": name, "pregrasp": hb.pose_of_mat(T_pre), "grasp": hb.pose_of_mat(T_g)})
                break  # one pitch per heading
        if len(cands) >= max_candidates:
            break
    log.info("left grasp", extra={"data": {"chosen": cands[0]["name"] if cands else None, "tried": tried}})
    if not cands:
        raise RuntimeError(f"no reachable left grasp for block at {c.round(3).tolist()} yaw {np.rad2deg(yaw):.1f}: {tried}")
    return {"candidates": cands, "n_candidates": len(cands)}
