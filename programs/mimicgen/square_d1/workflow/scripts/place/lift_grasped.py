"""Straight-up lift target from the hand pose reached at the grasp, plus where
the footprint fit put the ring relative to that hand (the expected in-hand offset)."""

from typing import Any, TypedDict

from gap import NodeContext


class Output(TypedDict):
    lift_pose: dict[str, Any]
    grasp_ee: dict[str, Any]
    expected_offset: list[float]


def run(ctx: NodeContext, peg_top_z: float, nut_center: dict[str, float], tcp_drop_m: float = 0.10, clear_m: float = 0.05) -> Output:
    ee = ctx.tool("robot.get_ee_pose")["pose"]
    lift = {"position": dict(ee["position"]), "rotation": dict(ee["rotation"])}
    lift["position"]["z"] = float(peg_top_z + 0.01 + clear_m + tcp_drop_m)
    off = [float(nut_center["x"] - ee["position"]["x"]), float(nut_center["y"] - ee["position"]["y"])]
    return {"lift_pose": lift, "grasp_ee": ee, "expected_offset": off}
