"""Router: held -> lift, missed -> retry/give up, from the measured jaw opening."""

from gap import NodeContext


def run(ctx: NodeContext, held: bool) -> dict:
    return {"route": "held" if held else "missed"}
