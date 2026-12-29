"""Move the open hand above the bowl rim, keeping the wrist yaw it already has.

The jaws spread along the wrist camera image x axis (seen in the wrist image: both
fingertips sit at the bottom, left and right), so the closing axis in the base frame is
the wrist camera pose x axis. The grasp point is the rim point on that axis on the side
given by (side_x, side_y), so the jaws pinch the bowl wall radially; the wrist turns by the smallest yaw that
puts the closing axis on that direction
(the far rim is out of reach for a top-down hand: the elbow straightens at x~0.8)."""
import importlib.util
import logging
import os
import numpy as np
from gap import NodeContext
from gap_core.types import Quaternion, Vec3

_spec = importlib.util.spec_from_file_location("gap_bowl_servo", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib", "servo.py"))
servo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(servo)
log = logging.getLogger(__name__)

from scipy.spatial.transform import Rotation


def run(ctx: NodeContext, bowl: Vec3, finger_drop: float, rim_offset: float = 0.045, hover: float = 0.03,
        side_x: float = -1.0, side_y: float = 0.0, tol: float = 0.01, rtol: float = 0.06, max_steps: int = 45):
    pose = ctx.tool("robot.get_ee_pose")["pose"]
    r0 = pose["rotation"]
    cams = ctx.tool("robot.get_observation")["cameras"]
    cams = list(cams.values()) if isinstance(cams, dict) else cams
    q = next(c for c in cams if c["name"] == "robot0_eye_in_hand")["pose"]["rotation"]
    cur = Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()[:, 0]
    side = np.array([side_x, side_y]) / np.hypot(side_x, side_y)
    # smallest wrist yaw that puts the closing axis along +-side (jaws are symmetric)
    delta = np.arctan2(side[1], side[0]) - np.arctan2(cur[1], cur[0])
    delta = (delta + np.pi / 2) % np.pi - np.pi / 2
    Ryaw = Rotation.from_euler("z", delta)
    rq = (Ryaw * Rotation.from_quat([r0["x"], r0["y"], r0["z"], r0["w"]])).as_quat()
    rot = {"x": float(rq[0]), "y": float(rq[1]), "z": float(rq[2]), "w": float(rq[3])}
    target = [bowl["x"] + rim_offset * side[0], bowl["y"] + rim_offset * side[1], bowl["z"] + hover + finger_drop]
    r = servo.move(ctx, target, rot, grip=-1.0, max_steps=max_steps, tol=tol, rtol=rtol)
    log.info("approach", extra={"data": {"yaw_deg": float(np.degrees(delta)), **r}})
    gx = {"x": float(target[0]), "y": float(target[1]), "z": float(target[2])}
    return {"rotation": rot, "grasp_xy": gx, "steps": r["steps"], "err": r["err"]}
