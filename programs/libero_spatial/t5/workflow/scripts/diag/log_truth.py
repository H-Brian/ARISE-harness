"""Log the hand position at this stage."""
from typing import TypedDict
import logging

log = logging.getLogger(__name__)


class Output(TypedDict):
    ok: bool


def run(ctx, tag: str = "") -> Output:
    d = {}
    ee = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    d["ee"] = [round(ee[k], 4) for k in "xyz"]
    log.info("stage_" + tag, extra={"data": d})
    return {"ok": True}
