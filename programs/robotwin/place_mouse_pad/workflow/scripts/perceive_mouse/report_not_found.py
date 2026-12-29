"""Turn a perception miss into the subgraph's not_found exit, with the evidence as the message."""

from typing import TypedDict

from gap import NodeContext


class Output(TypedDict):
    evidence: str


def run(ctx: NodeContext, evidence: str = "", what: str = "object") -> Output:
    raise RuntimeError(f"{what} not found: {evidence}")
