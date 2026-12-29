"""Raise with the upstream evidence so the trial's termination reason carries it."""

from gap import NodeContext


def run(ctx: NodeContext, why: str = "") -> None:
    raise ValueError(f"seal not found: {why}")
