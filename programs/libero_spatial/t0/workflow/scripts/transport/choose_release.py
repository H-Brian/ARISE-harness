"""Route after lowering: release onto an upright plate, keep holding on an upturned one."""
from typing import TypedDict
from gap import NodeContext


class Output(TypedDict):
    route: str


def run(ctx: NodeContext, route: str) -> Output:
    return {"route": "hold" if route == "hold" else "release"}
