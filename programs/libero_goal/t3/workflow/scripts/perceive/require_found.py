"""Gate: stop the subgraph (through its error exit) when the perception step before it found nothing."""
from typing import TypedDict
from gap import NodeContext


class Output(TypedDict):
    ok: bool


def run(ctx: NodeContext, route: str, evidence: str = "") -> Output:
    if route != "found":
        raise RuntimeError(f"perception not found: {evidence}")
    return {"ok": True}
