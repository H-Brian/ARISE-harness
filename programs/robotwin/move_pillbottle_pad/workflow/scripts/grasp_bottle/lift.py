"""Lift the grasped bottle straight up, keeping the grasp rotation.

Records the gripper centre actually reached at the grasp (``robot.get_tcp_pose``)
before lifting, so the placement can carry the bottle-to-hand offset over.
A straight lift near the edge of the arm's reach can be refused by the planner,
so the lift walks down a short ladder of heights (and, last, a lift that also
draws the hand 3 cm toward the robot) until one plans.
"""

import logging
from typing import TypedDict

from gap import NodeContext

logger = logging.getLogger(__name__)

#: (dz, dy) rungs [m]; the bottle base only has to clear the 2 mm pad.
LADDER = [(0.08, 0.0), (0.06, 0.0), (0.045, 0.0), (0.06, -0.03), (0.035, -0.03), (0.025, 0.0)]


class Output(TypedDict):
    grasp_tcp_actual: dict
    grasp_rotation: dict
    lift_m: float


def run(ctx: NodeContext, arm_id: int) -> Output:
    tcp = ctx.tool("robot.get_tcp_pose", arm_id=int(arm_id))["pose"]
    ee = ctx.tool("robot.get_ee_pose", arm_id=int(arm_id))["pose"]
    errors = []
    for dz, dy in LADDER:
        pose = {"position": {"x": ee["position"]["x"], "y": ee["position"]["y"] + dy,
                             "z": ee["position"]["z"] + dz},
                "rotation": ee["rotation"]}
        try:
            ctx.tool("robot.go_to_pose", arm_id=int(arm_id), pose=pose)
        except Exception as exc:  # a refused plan raises and nothing moves
            errors.append(f"dz={dz} dy={dy}: {exc}")
            continue
        logger.info(f"lifted dz={dz} dy={dy} after {len(errors)} refusal(s); tcp at grasp {tcp['position']}")
        return {"grasp_tcp_actual": tcp["position"], "grasp_rotation": ee["rotation"], "lift_m": dz}
    raise RuntimeError("lift refused at every rung: " + "; ".join(errors))
