"""Route the pick: the bread is held, or the grasp missed."""

from __future__ import annotations

from typing import Literal, TypedDict

from gap import NodeContext


class Output(TypedDict):
    route: Literal["grasped", "missed"]


def run(ctx: NodeContext, route: str) -> Output:
    return {"route": "grasped" if route == "grasped" else "missed"}
