"""Close on the rim (holding the hand still), lift straight up, then read the jaw opening:
a jaw stopped by the bowl wall stays open by the wall thickness, an empty jaw closes fully."""
from typing import TypedDict
import logging
import numpy as np
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    gripper_fraction: float
    ee_pose_at_grasp: dict


def _pose(ctx):
    p = ctx.tool("robot.get_ee_pose")["pose"]
    return p


def run(ctx, lift_dz: float = 0.07, close_steps: int = 10, lift_steps: int = 25, min_fraction: float = 0.002) -> Output:
    ee = _pose(ctx)
    hold = np.array([ee["position"][k] for k in "xyz"])
    for _ in range(close_steps):
        cur = _pose(ctx)
        e = hold - np.array([cur["position"][k] for k in "xyz"])
        c = np.clip(3.0 * e / 0.05, -1, 1)
        ctx.tool("sim.apply_policy_action", action=[float(c[0]), float(c[1]), float(c[2]), 0.0, 0.0, 0.0, 1.0])
    q = ee["rotation"]
    rot = Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]])
    tgt = hold + np.array([0.0, 0.0, lift_dz])
    for i in range(lift_steps):
        cur = _pose(ctx)
        pos = np.array([cur["position"][k] for k in "xyz"])
        e = tgt - pos
        if np.linalg.norm(e) < 0.015:
            break
        c = 3.0 * e / 0.05
        n = np.linalg.norm(c)
        if n > 1:
            c = c / n
        cq = cur["rotation"]
        rv = (rot * Rotation.from_quat([cq["x"], cq["y"], cq["z"], cq["w"]]).inv()).as_rotvec()
        r = np.clip(2.0 * rv / 0.5, -1, 1)
        ctx.tool("sim.apply_policy_action", action=[float(c[0]), float(c[1]), float(c[2]), float(r[0]), float(r[1]), float(r[2]), 1.0])
    obs = ctx.tool("robot.get_observation")
    ps = [float(x) for x in np.asarray(obs["arms"][0].get("proprio_state")).ravel()]
    fingers = ps[-2:]
    g = {"fraction": obs["arms"][0].get("gripper_fraction"), "fingers": fingers, "opening_m": abs(fingers[0] - fingers[1])}
    frac = float(g["opening_m"])
    route = "held" if frac >= min_fraction else "empty"
    log.info("grip", extra={"data": {"gripper": g, "route": route}})
    return {"route": route, "gripper_fraction": frac, "ee_pose_at_grasp": ee}
