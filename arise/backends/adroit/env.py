"""Gymnasium-Robotics' AdroitHandDoor-v1: the ADROIT hand (24-DoF Shadow hand) on a 4-DoF floating arm opens a latched door.

Actions are 28 absolute joint targets normalised to [-1, 1] at 100 Hz (arm 4, wrist 2, fingers 22). The seed of a reset
draws the position of the door frame. Success: the door hinge angle reaches 1.35 rad."""
from __future__ import annotations

import random

import mujoco
import numpy as np

OPEN_ANGLE = 1.35


class AdroitEnv:
    def __init__(self, env_name: str):
        import gymnasium
        import gymnasium_robotics

        gymnasium.register_envs(gymnasium_robotics)
        self.gym = gymnasium.make(env_name).unwrapped
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}

    @property
    def model(self):
        return self.gym.model

    @property
    def data(self):
        return self.gym.data

    def reset(self, seed: int) -> None:
        np.random.seed(seed % (2 ** 32))
        random.seed(seed)
        self.gym.reset(seed=seed)

    def step(self, action) -> None:
        self.gym.step(np.asarray(action, dtype=np.float64))

    def door_angle(self) -> float:
        return float(self.data.joint("door_hinge").qpos[0])

    def latch_angle(self) -> float:
        return float(self.data.joint("latch").qpos[0])

    def success(self) -> bool:
        return self.door_angle() >= OPEN_ANGLE

    def camera_names(self) -> list[str]:
        return [self.model.camera(i).name for i in range(self.model.ncam)]

    def render(self, camera: str, width: int, height: int, depth: bool = False) -> np.ndarray:
        """RGB (uint8) or metric depth (float32) of a scene camera, row 0 at the top."""
        if (width, height) not in self._renderers:
            self._renderers[width, height] = mujoco.Renderer(self.model, height=height, width=width)
        renderer = self._renderers[width, height]
        renderer.update_scene(self.data, camera=camera)
        if not depth:
            return np.array(renderer.render())
        renderer.enable_depth_rendering()
        try:
            return np.array(renderer.render()).astype(np.float32)
        finally:
            renderer.disable_depth_rendering()

    def close(self) -> None:
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers = {}
        self.gym.close()
