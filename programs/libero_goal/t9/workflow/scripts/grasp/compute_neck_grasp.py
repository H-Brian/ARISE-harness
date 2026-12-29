"""Top-down neck grasp poses for an upright bottle from its perceived axis.

The hand keeps the arm's home down-facing orientation (jaws closing along world x), so no wrist
flip is needed; the grip point sits `grip_height_m` above the bottle base on the neck."""

from typing import TypedDict

from gap import NodeContext

DOWN = {"w": 0.0, "x": 0.7071067811865476, "y": -0.7071067811865476, "z": 0.0}


class Output(TypedDict):
    pregrasp: dict
    grasp: dict
    lift: dict


def _pose(x, y, z):
    return {"position": {"x": float(x), "y": float(y), "z": float(z)}, "rotation": dict(DOWN)}


def run(ctx: NodeContext, axis_top: dict, base_z: float, grip_height_m: float = 0.115,
        pre_clearance_m: float = 0.04, lift_z: float = 0.40, tcp_m: float = 0.10) -> Output:
    x, y, top_z = axis_top["x"], axis_top["y"], axis_top["z"]
    # poses are for the hand frame; the jaws' grip point lies tcp_m beyond it along the approach (down)
    gz = base_z + grip_height_m + tcp_m
    return {"pregrasp": _pose(x, y, top_z + tcp_m + pre_clearance_m), "grasp": _pose(x, y, gz),
            "lift": _pose(x, y, lift_z + tcp_m)}
