"""TCP xy that puts the held bowl's centre over the plate centre.

The bowl hangs from the jaws at the offset (bowl centre - TCP) measured at grasp time.
"""
from __future__ import annotations

from typing import TypedDict

from gap import NodeContext


class Output(TypedDict):
    tcp_target: dict


def run(ctx: NodeContext, plate_center: dict, bowl_center: dict, grasp_tcp: dict,
        bias_x: float = 0.0, bias_y: float = 0.0) -> Output:
    ox = float(bowl_center["x"]) - float(grasp_tcp["x"])
    oy = float(bowl_center["y"]) - float(grasp_tcp["y"])
    return {"tcp_target": {"x": float(plate_center["x"]) - ox + bias_x,
                           "y": float(plate_center["y"]) - oy + bias_y,
                           "z": float(plate_center["z"])}}
