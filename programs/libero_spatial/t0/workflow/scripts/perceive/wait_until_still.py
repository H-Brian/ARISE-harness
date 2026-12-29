"""Hold the arm still until the scene in the agentview depth stops moving.

Right after a reset some objects can still be falling, sliding or tipping over
(a bowl dropped onto the plate rim, a plate flipping). Perceiving a moving scene
puts the grasp where the bowl was, not where it ends up. Two agentview depth
frames `gap_steps` control steps apart are compared over the table work volume;
the scene is still once fewer than `max_changed_px` pixels moved by more than
5 mm, `n_still` times in a row, or the `max_wait_steps` budget is spent.
"""
import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    waited_steps: int
    still: bool
    changes: list


def _depth(ctx: NodeContext, cam: str) -> np.ndarray:
    o = ctx.tool("robot.get_observation")
    c = next(c for c in o["cameras"] if c.get("name") == cam)
    return np.asarray(c["depth"], dtype=np.float32)


def run(ctx: NodeContext, camera_name: str = "agentview", gap_steps: int = 4, max_changed_px: int = 60,
        n_still: int = 1, max_wait_steps: int = 60, rows: list | None = None) -> Output:
    r0, r1 = (rows or [150, 512])
    prev = _depth(ctx, camera_name)[r0:r1]
    waited, run_still, changes = 0, 0, []
    while waited < max_wait_steps:
        ctx.tool("robot.wait_steps", steps=int(gap_steps))
        waited += int(gap_steps)
        cur = _depth(ctx, camera_name)[r0:r1]
        n = int((np.abs(cur - prev) > 0.005).sum())
        changes.append(n)
        prev = cur
        run_still = run_still + 1 if n < max_changed_px else 0
        if run_still >= n_still:
            break
    still = run_still >= n_still
    log.info("settle", extra={"data": {"waited": waited, "still": still, "changes": changes}})
    return {"waited_steps": waited, "still": still, "changes": changes}
