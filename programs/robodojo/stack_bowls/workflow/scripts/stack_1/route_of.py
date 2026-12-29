"""Pass a plan's route on so the subgraph can branch: 'relay' -> a second, fresh look-plan-move leg; 'move' -> verify."""
from typing import TypedDict


class Output(TypedDict):
    route: str


def run(ctx, route: str = "move") -> Output:
    return {"route": str(route)}
