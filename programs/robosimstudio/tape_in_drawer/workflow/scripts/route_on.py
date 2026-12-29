"""Route on the verdict a script node returned (its `route` field)."""
from typing import TypedDict
from gap import NodeContext


class Output(TypedDict):
    route: str


def run(ctx: NodeContext, route: str) -> Output:
    return {"route": str(route)}
