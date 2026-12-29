"""Adroit Door (Gymnasium-Robotics AdroitHandDoor-v1), in process, camera-only GaP surface.

The scene of a trial is `env.reset(seed=trial_seed)`, which draws the position of the door frame. An episode ends at the
first control step whose door angle reaches 1.35 rad (success), when the program returns, or at the task's horizon.
Cameras are cameras of the original scene, rendered with noise-free metric depth."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from arise import profiles
from arise.backends.base import InProcessBackend
from arise.episodes import audit_trace, json_safe
from arise.evidence import LOGS_FILE, STEPS_FILE, ScriptLogs, StepLog, episode_evidence, joint_margins
from arise.graph_report import graph_trace_summary, settle_trace


class EpisodeOver(Exception):
    """A control step after the episode has ended (success or horizon)."""


class AdroitBackend(InProcessBackend):
    """``environment``: env_name (the Gymnasium id) and cameras (names in the scene)."""

    def __init__(self, task: Mapping[str, Any]):
        super().__init__(task)
        if self.profile != "vision":
            raise ValueError("the Adroit backend has the vision profile only")
        self.env_name = str(task["environment"]["env_name"])
        os.environ.setdefault("MUJOCO_GL", "egl")   # read when mujoco is first imported

    def vision_sim_tools(self) -> frozenset[str]:
        return frozenset()

    def check_code_policy(self, path: Path) -> None:
        raise RuntimeError("the Adroit backend runs graphs only")

    # --- env -------------------------------------------------------------------------------

    def make_env(self, *, render: bool, camera: str, width: int, height: int, render_gpu: int) -> Any:
        del render, camera, width, height
        visible = [v.strip() for v in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if v.strip()]
        device = visible[render_gpu] if render_gpu < len(visible) else str(render_gpu)
        if device.isdigit() and (visible or render_gpu > 0):   # otherwise MuJoCo takes the first device that works
            os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", device)
        from arise.backends.adroit.env import AdroitEnv
        return AdroitEnv(self.env_name)

    def reset(self, env: Any, seed: int | None = None) -> Mapping[str, Any]:
        env.reset(int(seed or 0))
        return {}

    def success(self, env: Any) -> bool:
        return env.success()

    def state(self, env: Any, observation: Mapping[str, Any], timestep: int) -> Mapping[str, Any]:
        return {"timestep": int(timestep), "qpos": env.data.qpos.copy(), "qvel": env.data.qvel.copy(),
                "door_frame_pos": env.data.body("frame").xpos.copy(), **self._summary(env)}

    def state_schema(self, env: Any | None = None) -> Mapping[str, Any]:
        return {"read_only": True, "frame": "MuJoCo world, z up, metres and radians",
                "keys": {"qpos": "30 = 28 hand joints (arm 4, wrist 2, fingers 22), door hinge, latch",
                         "qvel": "30, same order", "door_frame_pos": "[x, y, z] of the door frame, drawn at reset",
                         "door_angle": "door hinge angle; success at 1.35", "latch_angle": "latch angle",
                         "native_success": "door_angle >= 1.35"}}

    def action_spec(self) -> Mapping[str, Any]:
        return {"controller": "absolute joint position targets, 100 Hz", "shape": [28], "range": [-1.0, 1.0],
                "components": ["arm(4)", "wrist(2)", "fingers(22)"]}

    @staticmethod
    def _summary(env: Any) -> dict[str, Any]:
        return {"door_angle": env.door_angle(), "latch_angle": env.latch_angle(), "native_success": env.success()}

    # --- episodes ----------------------------------------------------------------------------

    def run_one(self, env: Any, kind: str, artifact: Any, seed: int, config: Mapping[str, Any]) -> dict[str, Any]:
        if kind != "graph":
            raise RuntimeError("the Adroit backend runs graphs only")
        import gap
        from arise.backends.adroit.connector import AdroitConnector
        from arise.backends.adroit.hand import ARM_WRIST

        graph, horizon = Path(artifact), int(config["horizon"])
        cameras = profiles.cameras(self.task)
        width, height = profiles.camera_size(self.task, config["width"], config["height"])
        video_path = Path(config["video_dir"]) / f"seed_{seed}.mp4" if config["video_dir"] else None
        frames: list[np.ndarray] = []
        log, steps, done = StepLog(), 0, False
        ranges = {name: env.model.joint(name).range.tolist() for name in ARM_WRIST}

        def record(action: np.ndarray) -> None:
            margins = joint_margins({name: float(env.data.joint(name).qpos[0]) for name in ranges}, ranges)
            log.add(steps, action, margins, self._summary(env))
            if video_path is not None and steps % config["video_stride"] == 0:
                frames.append(env.render(cameras[0], config["width"], config["height"]))

        def step(action: np.ndarray) -> None:
            nonlocal steps, done
            if done or steps >= horizon:
                raise EpisodeOver("success" if done else f"horizon of {horizon} control steps")
            env.step(action)
            steps += 1
            done = env.success()
            record(action)

        connector = AdroitConnector(env, step, cameras=cameras, width=width, height=height, seed=seed)
        allowed = self.tool_allowed()
        profiles.filter_connector_tools(connector, allowed)
        connector.reset()
        record(np.zeros(28))
        trace_dir = Path(config["trace_dir"]) / f"seed_{seed}"
        logs = ScriptLogs([graph, trace_dir]).install()
        try:
            result = gap.execute(graph, connector, trace_dir=trace_dir, checkpoints="warn",
                                 skills=profiles.skill_paths(self.task) or None)
        finally:
            logs.remove()
        trace_path = str(result.trace_path) if result.trace_path else None
        violations = audit_trace(Path(trace_path), allowed) if trace_path else []
        success = done and not violations
        if violations:
            reason = f"surface_violation: {', '.join(violations)}"
        elif success:
            reason = "native_success"
        elif steps >= horizon:
            reason = "horizon"
        elif result.error is not None:
            reason = f"{type(result.error).__name__}: {result.error}"
        else:
            reason = f"graph_{result.exit_status or 'finished'}_without_native_success"
        if frames:
            import imageio
            video_path.parent.mkdir(parents=True, exist_ok=True)
            imageio.mimsave(video_path, frames, fps=max(1, 100 // config["video_stride"]))
        if trace_path:
            log.dump(Path(trace_path) / STEPS_FILE)
            logs.dump(Path(trace_path) / LOGS_FILE)
        summary = graph_trace_summary(trace_path)
        trace_path, failure_context = settle_trace(trace_path, success, config.get("trace_level", "summary"))
        evidence = episode_evidence(log.rows, int(config.get("trace_steps") or 0))
        row = {
            "seed": seed, "success": success, "steps": steps, "reward": float(success), "termination_reason": reason,
            "close_kind": result.exit_status, "events": (summary or {}).get("logs", []),
            "initial": evidence["initial"], "final": evidence["final"],
            "joint_margin": evidence["joint_margin"], "pinned_joints": evidence["pinned_joints"],
            "trace": None if success else evidence["trace"],
            "video": str(video_path) if frames else None,
            "graph": {"exit_status": result.exit_status, "execution_success": result.success,
                      "duration_seconds": result.duration_s, "trace_path": trace_path, "trace_summary": summary,
                      "checkpoints": json_safe(result.checkpoint_results),
                      "error": str(result.error) if result.error else None},
        }
        if failure_context is not None:
            row["graph_failure_context"] = failure_context
        return row
