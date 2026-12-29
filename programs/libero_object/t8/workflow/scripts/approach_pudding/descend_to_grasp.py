"""Re-centre over the refined grasp point at hover height, then a vertical descend to the
pinch height. A servo that stops a few millimetres short is accepted (the pads are 16 mm
tall); anything further off raises with the measured shortfall."""
import logging
from typing import TypedDict

from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    reached_z: float
    shortfall_m: float


def run(ctx: NodeContext, grasp_pose: dict, pre_grasp_pose: dict, tolerance: float = 0.006,
        max_steps: int = 25, accept_shortfall: float = 0.012) -> Output:
    ctx.tool("robot.go_to_pose_cartesian", pose=pre_grasp_pose)
    err = ""
    try:
        ctx.tool("robot.go_to_pose", pose=grasp_pose, tolerance=float(tolerance), max_steps=int(max_steps))
    except Exception as e:  # servo stopped short: judged below from the arm's own reading
        err = str(e)[:200]
    p = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    t = grasp_pose["position"]
    short = float(p["z"] - t["z"])
    lat = float(((p["x"] - t["x"]) ** 2 + (p["y"] - t["y"]) ** 2) ** 0.5)
    log.info("descend", extra={"data": {"reached": [p["x"], p["y"], p["z"]], "target": [t["x"], t["y"], t["z"]],
                                        "shortfall": short, "lateral": lat, "servo": err}})
    if short > accept_shortfall or lat > 0.012:
        raise RuntimeError(f"descend stopped {short*1000:.1f} mm above and {lat*1000:.1f} mm beside the grasp pose: {err}")
    return {"reached_z": float(p["z"]), "shortfall_m": short}
