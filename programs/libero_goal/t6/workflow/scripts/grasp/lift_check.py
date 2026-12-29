"""Lift the closed hand straight up and judge the hold from the hand's own finger reading.

The two finger joint positions (the public gripper opening, the last two entries
of the arm's proprio state) give the jaw width: closed on the ~4 cm box it stays
near 4 cm, closed on nothing it goes to ~0. (robot.get_gripper's open fraction
reads 0.0 on this connector both when holding and when empty, so it is logged
but not used.)
"""
import logging
from typing import Any, TypedDict

logger = logging.getLogger(__name__)


class Output(TypedDict):
    lifted_pose: dict
    jaw_width_m: float
    route: str


def run(ctx: Any, lift_m: float = 0.06, min_width_m: float = 0.012, max_width_m: float = 0.075) -> Output:
    pose = ctx.tool("robot.get_ee_pose")["pose"]
    target = {"position": dict(pose["position"]), "rotation": dict(pose["rotation"])}
    target["position"]["z"] = float(target["position"]["z"]) + float(lift_m)
    ctx.tool("robot.go_to_pose_cartesian", pose=target)
    arm = ctx.tool("robot.get_observation")["arms"][0]
    prop = [float(v) for v in arm.get("proprio_state", [])]
    width = abs(prop[-2] - prop[-1]) if len(prop) >= 2 else -1.0
    logger.info("hold", extra={"data": {"jaw_width_m": width, "fraction": arm.get("gripper_fraction")}})
    if not (min_width_m <= width <= max_width_m):
        raise RuntimeError(f"nothing held after lift: jaw width {width:.4f} m outside [{min_width_m}, {max_width_m}]")
    return {"lifted_pose": ctx.tool("robot.get_ee_pose")["pose"], "jaw_width_m": width, "route": "held"}
