"""Vision check after release: is there a bowl-sized blob standing on the plate, centred on it?"""
import logging
from typing import TypedDict

from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    exit: str
    evidence: str
    xy_error: float


def run(ctx: NodeContext, blob: dict, plate_center: dict, xy_tol: float = 0.045) -> Output:
    best, err = None, 1e9
    for c in blob.get("candidates") or []:
        if not (0.07 <= c["length_m"] <= 0.15 and c["height_m"] >= 0.04):
            continue
        e = ((c["center"]["x"] - plate_center["x"]) ** 2 + (c["center"]["y"] - plate_center["y"]) ** 2) ** 0.5
        if e < err:
            best, err = c, e
    ok = best is not None and err <= xy_tol
    ev = (f"bowl blob {err*100:.1f} cm from plate centre, h={best['height_m']:.3f}" if best is not None
          else "no bowl-sized blob over the plate")
    log.info("verify", extra={"data": {"ok": ok, "evidence": ev}})
    return {"exit": "placed" if ok else "not_placed", "evidence": ev, "xy_error": float(min(err, 9.0))}
