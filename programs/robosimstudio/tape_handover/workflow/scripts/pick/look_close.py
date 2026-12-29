"""Put the left wrist camera straight above the tape (hand top-down) and re-fit the ring from that view.

pointing-wrist-cameras: the camera mount is read from one observation of the same arm (camera pose and
ee pose together), the hand pose is solved so the optical axis passes through the survey's ring centre,
the arm drives there, waits until still and takes a fresh observation. The ring is then re-found near
the survey estimate (picking-objects-by-axis: the grasp is rebuilt from the close look; disagreement
beyond agree_m routes back).
"""
import os
import sys
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common"))
import gaplib as G  # noqa: E402


class Output(TypedDict):
    route: str
    tape: dict
    look_pose: dict
    shift_m: float
    evidence: str


def run(ctx: NodeContext, tape: dict, arm_id: int = 0, look_height_m: float = 0.13,
        agree_m: float = 0.02, step: float = 0.08) -> Output:
    obs0 = ctx.tool("robot.get_observation")
    cam0 = G.camera(obs0, "left_wrist")
    e0 = G.arm_ee(obs0, arm_id)
    mount = np.linalg.inv(e0) @ G.cam_matrix(cam0)
    c = np.asarray(tape["center"], float)
    tried = []
    for hgt in (look_height_m, look_height_m - 0.02, look_height_m + 0.02, look_height_m - 0.04):
        Rtd = G.frame((0, 0, -1), (0, 1, 0), (0, 0, 0))
        cam_off = Rtd[:3, :3] @ mount[:3, 3]
        d = Rtd[:3, :3] @ mount[:3, 2]
        z_tcp = c[2] + hgt
        cam_z = z_tcp + cam_off[2]
        if d[2] > -0.2:
            raise RuntimeError(f"left wrist camera does not look down from a top-down hand (axis {d})")
        t = (c[2] + 0.024 - cam_z) / d[2]
        p = np.array([c[0] - cam_off[0] - t * d[0], c[1] - cam_off[1] - t * d[1], z_tcp])
        target = G.frame((0, 0, -1), (0, 1, 0), p)
        ok, why = G.move(ctx, target, arm_id, "joint", step=step, n=20)
        if ok:
            break
        tried.append(f"h={hgt:.2f}: {why}")
    else:
        return {"route": "unreachable", "tape": tape, "look_pose": {}, "shift_m": 0.0,
                "evidence": "; ".join(tried)}
    obs = ctx.tool("robot.get_observation")
    cam = G.camera(obs, "left_wrist")
    plane = (tape["plane_point"], tape["plane_normal"])
    r = G.find_ring(cam, (c[0] - 0.12, c[0] + 0.12, c[1] - 0.12, c[1] + 0.12), plane=None, near=c,
                    near_radius=0.09)
    look = G.pose(G.ee(ctx, arm_id))
    if r.get("route") != "found":
        return {"route": "not_found", "tape": tape, "look_pose": look, "shift_m": 0.0,
                "evidence": f"close look: {r.get('evidence')}"}
    shift = float(np.linalg.norm(np.subtract(r["center"][:2], c[:2])))
    r["camera"] = "left_wrist_close"
    if shift > agree_m:
        return {"route": "disagree", "tape": r, "look_pose": look, "shift_m": shift,
                "evidence": f"close look moved the ring {shift * 1000:.1f} mm from the survey"}
    return {"route": "found", "tape": r, "look_pose": look, "shift_m": shift,
            "evidence": f"close look: {r['evidence']}; moved {shift * 1000:.1f} mm from the survey"}
