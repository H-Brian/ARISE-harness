"""The Adroit backend: the Door program passes the static check, and the connector gives RGB-D frames and no sim.* tool."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from arise import profiles  # noqa: E402
from arise.backends.base import load_backend  # noqa: E402

PROGRAM = ROOT / "programs" / "adroit" / "door"


def _backend():
    return load_backend(json.loads((PROGRAM / "task.json").read_text()))


def test_program_uses_no_simulator_tool():
    assert profiles.surface_violations(PROGRAM / "workflow", _backend().tool_allowed(), "vision") == []


def test_connector_is_camera_only():
    backend = _backend()
    pytest.importorskip("gymnasium_robotics")   # installed by setup/adroit.sh
    env = backend.make_env(render=True, camera="vil_camera", width=240, height=240, render_gpu=0)
    from arise.backends.adroit.connector import AdroitConnector
    try:
        connector = AdroitConnector(env, env.step, cameras=["vil_camera"], width=240, height=240, seed=1000000)
        connector.reset()
        assert all(name.startswith("robot.") for name in connector.tool_registry._tools)
        frame = connector._camera_frame("vil_camera")
        assert set(frame) == {"name", "rgb", "depth", "intrinsics", "pose"}
        assert frame["rgb"].shape == (240, 240, 3) and frame["rgb"].std() > 0
        assert np.isfinite(frame["depth"]).all() and frame["depth"].min() > 0
        frame_pos = env.data.body("frame").xpos.copy()
        connector.reset(1000001)
        assert not np.allclose(frame_pos, env.data.body("frame").xpos)   # the seed draws the door's position
        connector.reset(1000000)
        assert np.allclose(frame_pos, env.data.body("frame").xpos)
    finally:
        env.close()
