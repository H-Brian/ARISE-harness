"""Name the subgraph exit this path reaches (read by the subgraph's ``exit.router_field``)."""

from typing import TypedDict

from gap import NodeContext


class Output(TypedDict):
    exit: str


def run(ctx: NodeContext, value: str) -> Output:
    return {"exit": value}
