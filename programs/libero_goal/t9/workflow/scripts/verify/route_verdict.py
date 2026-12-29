"""Router: on_rack when the camera measurement found the bottle lying on the board, else not_on_rack."""

from gap import NodeContext


def run(ctx: NodeContext, on_rack: bool) -> dict:
    return {"route": "on_rack" if on_rack else "not_on_rack"}
