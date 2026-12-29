"""Find the door in one RGB-D frame: its hinge, its leaf and its handle.

Colour separates the parts and shape fitting places them. The red points left and right are the two posts; a circle
of the posts' radius fitted to each gives their axes, and the right one is the hinge line. The brown points between
them give the plane of the leaf. The grey points in front of that plane are the handle: a circle fitted to the round
hub gives the axis it turns about, and the lever is the thin bar standing out in front."""
import importlib.util
import pathlib
from typing import TypedDict

import numpy as np
from gap_core.types import Se3Pose

spec = importlib.util.spec_from_file_location("door_vision", pathlib.Path(__file__).with_name("door_vision.py"))
V = importlib.util.module_from_spec(spec); spec.loader.exec_module(V)


class Output(TypedDict):
    hinge: Se3Pose
    hub: Se3Pose
    lever: Se3Pose
    evidence: dict


def run(ctx, size: int = 480) -> Output:
    pts, col = V.look(ctx, size)
    high = pts[:, 2] > 0.03
    # posts
    red = pts[V.is_red(col) & high]
    mid = 0.5 * (np.percentile(red[:, 0], 2) + np.percentile(red[:, 0], 98))
    left = V.fit_circle(red[red[:, 0] < mid][:, :2], V.POST_R)
    hinge = V.fit_circle(red[red[:, 0] > mid][:, :2], V.POST_R)
    # leaf: its front plane
    wood = pts[V.is_wood(col) & high & (pts[:, 0] > left[0]) & (pts[:, 0] < hinge[0]) & (np.abs(pts[:, 1] - hinge[1]) < 0.12)]
    face = wood[(wood[:, 0] > hinge[0] - 0.48) & (wood[:, 0] < hinge[0] - 0.14)]
    front_y = float(np.median(face[face[:, 1] < np.median(face[:, 1]) + 0.01][:, 1]))
    # handle
    metal = pts[V.is_metal(col) & high & (pts[:, 1] < front_y - 0.012) & (pts[:, 1] > front_y - 0.16)
                & (pts[:, 0] > left[0]) & (pts[:, 0] < hinge[0])]
    hub = metal[(metal[:, 1] > front_y - 0.09)]
    cx, cz = V.fit_circle(hub[:, [0, 2]], V.HUB_R)
    lever = metal[(metal[:, 0] > cx + V.HUB_R + 0.01)]
    ly, lz = V.fit_circle(lever[:, 1:], V.LEVER_R)
    return {"hinge": V.at(hinge[0], hinge[1], cz + V.HUB_BELOW_MID),       # on the hinge line, at the leaf's mid height
            "hub": V.at(cx, 0.5 * (front_y + V.LEAF_HALF + hinge[1]), cz),  # on the axis the handle turns about
            "lever": V.at(cx + V.LEVER_MID, ly, lz),                        # the middle of the lever
            "evidence": {"left_post": left.tolist(), "lever_tip_x": float(lever[:, 0].max()),
                         "points": {"posts": len(red), "leaf": len(wood), "hub": len(hub), "lever": len(lever)}}}
