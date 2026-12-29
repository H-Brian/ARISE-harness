"""Pose to back off to before looking again: the start-of-episode survey pose
(top-down hand 0.37 m above the table at x=0.46), from which the agentview
sees the whole table and the wrist camera looks down on the bowl area."""
from typing import TypedDict

from gap import NodeContext


class Output(TypedDict):
    pose: dict


def run(ctx: NodeContext, x: float = 0.46, y: float = 0.0, z: float = 0.37) -> Output:
    return {"pose": {"position": {"x": x, "y": y, "z": z},
                     "rotation": {"x": 0.70710678, "y": -0.70710678, "z": 0.0, "w": 0.0}}}
