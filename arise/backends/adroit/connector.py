"""GaP connector of the Adroit hand: palm motion, finger commands, proprioception and RGB-D cameras.

The palm follows a target that moves toward the goal by at most MAX_POS and MAX_ROT per control step. The connector has no
`sim.*` tools. The tools accept GaP's `arm_id`, which has no effect for a single arm."""
from __future__ import annotations

from typing import Any, Callable

import numpy as np

from arise.backends.adroit import hand as H
from arise.backends.adroit.geometry import from_se3, pose, pose_error, rotate_about, step_toward, to_se3, vec

MAX_POS, MAX_ROT = 0.012, 0.06   # m, rad per control step


class AdroitConnector:
    """`step` runs one control step (the episode's step gate); `cameras` are the ones the task declares."""

    def __init__(self, env: Any, step: Callable[[np.ndarray], None], *, cameras: list[str], width: int, height: int,
                 seed: int):
        from gap_core.tools import ToolRegistry

        self.env, self._step, self.seed = env, step, seed
        self.camera_names, self.width, self.height = list(cameras), int(width), int(height)
        self.t = 0
        self.control = H.Controller(env)
        self.start_motion()
        self.tool_registry = ToolRegistry()
        for name, (function, summary) in self.tools().items():
            self.tool_registry.register_callable(name, function, summary=summary)

    def reset(self, seed: int | None = None) -> dict:
        self.env.reset(self.seed if seed is None else int(seed))
        self.t = 0
        self.start_motion()
        return self.get_observation()

    def start_motion(self) -> None:
        self.control.start()
        self.target = H.palm(self.env)   # the commanded palm pose, moving toward the goal
        self.goal = self.target.copy()

    def step(self, action: np.ndarray) -> None:
        self._step(np.asarray(action, float))
        self.t += 1

    def move(self, fingers=None, max_pos: float = MAX_POS) -> None:
        self.target = step_toward(self.target, self.goal, max_pos, MAX_ROT)
        self.step(self.control.action(self.target, fingers))

    def tools(self) -> dict[str, tuple[Callable[..., Any], str]]:
        return {
            "robot.get_ee_pose": (self._get_ee_pose, "World pose of the palm."),
            "robot.get_observation": (
                self.get_observation, "Palm pose and target, arm/wrist and finger joints, finger command, step count."),
            "robot.go_to_pose": (
                self._go_to_pose, "Move the palm to a world pose (arm and wrist inverse kinematics); returns reached "
                                  "and errors."),
            "robot.rotate_palm": (
                self._rotate_palm, "Rotate the palm about a world axis through a point (turn a handle, swing about a "
                                   "hinge)."),
            "robot.set_hand": (
                self._set_hand, "Command a named hand shape (robot.describe_hand) with a closure, or 22 finger joint "
                                "targets."),
            "robot.wait": (self._wait, "Hold the current palm goal and finger command for N control steps."),
            "robot.describe_hand": (self._describe_hand, "Joint names, ranges and the named hand shapes."),
            "robot.list_cameras": (
                self._list_cameras, "The task's cameras (name, vertical field of view, camera-to-world pose, OpenCV "
                                    "axes)."),
            "robot.get_camera_frame": (
                self._camera_frame, "One camera's current RGB (uint8 HxWx3), metric depth (float32 HxW, m), intrinsics "
                                    "and camera-to-world pose (OpenCV axes)."),
        }

    # --- proprioception and cameras ----------------------------------------------------------

    def _get_ee_pose(self, arm_id: int = 0) -> dict:
        return {"pose": to_se3(H.palm(self.env)), "arm_id": 0}

    def get_observation(self) -> dict:
        q = self.env.data.qpos
        return {"t": self.t, "palm_pose": to_se3(H.palm(self.env)), "palm_target": to_se3(self.target),
                "arm_wrist_joints": vec(q[:H.NW]), "finger_joints": vec(q[H.NW:H.N_ROBOT]),
                "finger_command": vec(self.control.fingers)}

    def _camera_pose(self, name: str) -> dict:
        camera = self.env.data.camera(name)
        return to_se3(pose(camera.xpos, camera.xmat.reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])))

    def _list_cameras(self) -> dict:
        return {"cameras": [{"name": name, "fovy_deg": float(self.env.model.camera(name).fovy[0]),
                             "pose": self._camera_pose(name)} for name in self.camera_names],
                "default_size": [self.width, self.height]}

    def _camera_frame(self, camera_name: str, width: int | None = None, height: int | None = None) -> dict:
        if camera_name not in self.camera_names:
            from gap_core.errors import ToolError
            raise ToolError("robot.get_camera_frame", f"camera {camera_name!r} not found (cameras: {self.camera_names})")
        limit = self.env.model.vis.global_
        w, h = min(int(width or self.width), int(limit.offwidth)), min(int(height or self.height), int(limit.offheight))
        f = 0.5 * h / np.tan(np.radians(float(self.env.model.camera(camera_name).fovy[0])) / 2)
        return {"name": camera_name, "rgb": self.env.render(camera_name, w, h),
                "depth": self.env.render(camera_name, w, h, depth=True),
                "intrinsics": np.array([[f, 0.0, (w - 1) / 2.0], [0.0, f, (h - 1) / 2.0], [0.0, 0.0, 1.0]]),
                "pose": self._camera_pose(camera_name)}

    # --- motion ------------------------------------------------------------------------------

    def _go_to_pose(self, pose: dict, max_steps: int = 60, pos_tol: float = 0.01, rot_tol: float = 0.1,
                    speed: float = MAX_POS, raise_on_fail: bool = False, position_only: bool = False,
                    arm_id: int = 0) -> dict:
        """Move the palm to a world pose: the target moves toward it at most `speed` m (and 0.06 rad) per step; returns
        when the measured palm is within pos_tol / rot_tol (or after max_steps). position_only: only the palm's position
        is reached, its orientation is free and rot_tol is not checked."""
        self.goal, self.control.position_only = from_se3(pose), position_only
        reached, k = False, 0
        for k in range(1, int(max_steps) + 1):
            self.move(max_pos=speed)
            pos_err, rot_err = pose_error(H.palm(self.env), self.goal)
            reached = pos_err < pos_tol and (position_only or rot_err < rot_tol)
            if reached and np.allclose(self.target, self.goal):
                break
        self.control.position_only = False
        pos_err, rot_err = pose_error(H.palm(self.env), self.goal)
        if not reached and raise_on_fail:
            from gap_core.errors import ToolError
            raise ToolError("robot.go_to_pose",
                            f"not reached in {max_steps} steps (pos {pos_err:.4f} m, rot {rot_err:.3f} rad)")
        return {"reached": reached, "pos_err_m": pos_err, "rot_err_rad": rot_err, "steps": k}

    def _rotate_palm(self, axis: list, angle: float, point: list | None = None, rate: float = 0.05,
                     max_steps: int = 100, position_only: bool = False, arm_id: int = 0) -> dict:
        """Rotate the palm target by `angle` rad about the world line through `point` (default: the palm) along `axis`,
        `rate` rad per step; position_only: follow the arc's positions only."""
        start = self.target.copy()
        center = start[:3, 3].copy() if point is None else point
        n = max(1, int(np.ceil(abs(angle) / max(1e-4, rate))))
        self.control.position_only = position_only
        k = 0
        for k in range(1, min(n, int(max_steps)) + 1):
            self.goal = self.target = rotate_about(start, axis, angle * k / n, center)
            self.step(self.control.action(self.target))
        self.control.position_only = False
        return {"steps": k, "rotated_rad": angle * k / n}

    def _set_hand(self, shape: str = "open", closure: float = 1.0, settle_steps: int = 8, joints: list | None = None,
                  arm_id: int = 0) -> dict:
        """Command the fingers: a named shape scaled by closure in [0, 1] (0 = open), or 22 finger joint targets in
        radians (order: robot.describe_hand); holds the palm for settle_steps."""
        fingers = np.asarray(joints, float) if joints is not None else H.hand(shape, closure)
        if fingers.shape != (len(H.FINGERS),):
            raise ValueError(f"joints: {len(H.FINGERS)} finger joint targets (robot.describe_hand gives the order)")
        for _ in range(max(1, int(settle_steps))):
            self.move(fingers=fingers)
        return {"finger_command": vec(fingers)}

    def _wait(self, steps: int = 10) -> dict:
        for _ in range(max(1, int(steps))):
            self.move()
        return {"t": self.t}

    def _describe_hand(self, arm_id: int = 0) -> dict:
        joints = H.ARM_WRIST + H.FINGERS
        return {"arm_wrist_joints": H.ARM_WRIST, "finger_joints": H.FINGERS,
                "ranges": {j: vec(self.env.model.joint(j).range) for j in joints},
                "shapes": {k: vec(v) for k, v in H.SHAPES.items()}}
