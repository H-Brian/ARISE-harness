"""Route the carry loop: another bread to carry, or every bread is in the basket."""

from __future__ import annotations

import logging
from typing import Literal, TypedDict

from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    route: Literal["found", "none"]


def run(ctx: NodeContext, route: str) -> Output:
    return {"route": "found" if route == "found" else "none"}
