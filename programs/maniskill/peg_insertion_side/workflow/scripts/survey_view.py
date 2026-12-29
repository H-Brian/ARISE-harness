"""Move the hand to the survey pose: hand camera looking straight down over the peg's area, the arm high and
off to the robot's right so the fixed base camera sees the box's front face unobstructed (pointing-wrist-cameras,
specialised: the view pose is fixed by the workspace layout rather than solved per target)."""
import os
import sys
from typing import Any, TypedDict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pegvision as pv  # noqa: E402
from gap import NodeContext  # noqa: E402


class Output(TypedDict):
    route: str
    survey_pose: dict
    pos_err_m: float
    evidence: str


def run(ctx: NodeContext, position: Any = (0.615, -0.20, 0.45), yaw: float = -1.5708, arm_id: int = 0) -> Output:
    T = np.eye(4)
    T[:3, :3] = pv.topdown_rot(float(yaw))
    T[:3, 3] = np.asarray(position, dtype=np.float64)
    res = pv.servo(ctx, T, arm_id)
    waited = pv.wait_still(ctx, arm_id)
    got = pv.ee_matrix(ctx, arm_id)
    dp, da = pv.pose_error(got, T)
    if dp > 0.03 or da > 5.0:
        raise RuntimeError(f"unreachable: survey pose missed by {dp * 1000:.1f} mm / {da:.1f} deg ({res['status'][:120]})")
    route = "ready"
    return {"route": route, "survey_pose": pv.pose_dict(got), "pos_err_m": dp,
            "evidence": f"survey move {res['status']}; rests {dp * 1000:.1f} mm / {da:.1f} deg off after {waited} "
                        f"settle steps"}
