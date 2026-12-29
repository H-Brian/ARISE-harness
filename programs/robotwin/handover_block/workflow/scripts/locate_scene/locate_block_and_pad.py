"""Locate the red block and the blue pad from the fixed head + front RGB-D cameras.

Colour gates the pixels, depth puts them in the world. The block is a known 6 x 6 cm square column,
so its centre and heading come from fitting that square to the camera-facing side faces (its top is
often out of the head camera's view); its height comes from the highest red points. The pad is the
blue patch's footprint (1st-99th percentile box) and top height.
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

PAD_HALF = 0.05   # the pad is a 10 x 10 cm square (task description)


class Output(TypedDict):
    block_obb: OrientedBoundingBox
    pad_obb: OrientedBoundingBox
    block_yaw: float
    fit_cost: float


def run(ctx: NodeContext, observation: dict, min_points: int = 200) -> Output:
    red, cam_xy = hb.colour_points(observation, "red")
    red = red[(red[:, 2] > hb.TABLE_Z + 0.008) & (red[:, 2] < 1.2)]
    if len(red) < min_points:
        raise RuntimeError(f"block not found: {len(red)} red points (< {min_points})")
    cost, yaw, cxy = hb.fit_square(red[:, :2], cam_xy)
    top = float(np.percentile(red[:, 2], 99.5))
    bottom = hb.TABLE_Z
    # pad: head camera only, unshrunk mask (the front camera sees it at a grazing angle); x from the
    # footprint's middle, y from its near edge plus the known half side (the far edge reads short)
    blue, _ = hb.colour_points(observation, "blue", cameras=("head_camera",), erode=0)
    blue = blue[(blue[:, 2] > hb.TABLE_Z - 0.01) & (blue[:, 2] < hb.TABLE_Z + 0.03)]
    if len(blue) < min_points:
        raise RuntimeError(f"pad not found: {len(blue)} blue points (< {min_points})")
    lo, hi = np.percentile(blue[:, :2], 0.5, 0), np.percentile(blue[:, :2], 99.5, 0)
    pad_xy = np.array([(lo[0] + hi[0]) / 2, lo[1] + PAD_HALF])
    pad_top = float(np.percentile(blue[:, 2], 90))
    block = {
        "center": hb.v3([cxy[0], cxy[1], (top + bottom) / 2]),
        "extent": hb.v3([hb.BLOCK_HALF, hb.BLOCK_HALF, (top - bottom) / 2]),
        "orientation": hb.quat_wxyz(hb.rz(yaw)),
    }
    pad = {
        "center": hb.v3([pad_xy[0], pad_xy[1], pad_top]),
        "extent": hb.v3([PAD_HALF, PAD_HALF, 0.005]),
        "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
    }
    log.info("located", extra={"data": {"block_xy": [float(cxy[0]), float(cxy[1])], "block_yaw_deg": float(np.rad2deg(yaw)),
                                        "block_top": top, "fit_cost": cost, "n_red": int(len(red)),
                                        "pad_xy": [float(pad_xy[0]), float(pad_xy[1])], "pad_top": pad_top}})
    if cost > 0.004:
        raise RuntimeError(f"block square fit poor: cost {cost:.4f} m")
    return {"block_obb": block, "pad_obb": pad, "block_yaw": float(yaw), "fit_cost": cost}
