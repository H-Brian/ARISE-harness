"""Terminal guard: the second grasp attempt also closed on nothing."""

from typing import TypedDict

from gap import NodeContext


class Output(TypedDict):
    ok: bool


def run(ctx: NodeContext, fraction: float = -1.0) -> Output:
    raise RuntimeError(f"grasp missed twice: measured jaw width after the retry was {fraction * 1000:.1f} mm")
