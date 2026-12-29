from gap.runtime.verify import Checkpoint
# shared helpers inlined into each checkpoint module by build.py
import numpy as np
BASE = np.zeros(3)  # World snapshot is already in the connector frame


def _find(world, key):
    for n in world.body_names():
        if n == key:
            return world.body(n)
    for n in world.body_names():
        if n.startswith(key):
            return world.body(n)
    return None


def _pos(world, key):
    b = _find(world, key)
    return None if b is None else (np.asarray(b.position, float) - BASE)



def _pred(world):
    b = _find(world, "akita_black_bowl_1")
    return bool(b is not None and b.is_grasped())


def _diag(world):
    d = {}
    r = world.robot()
    d["ee"] = (np.asarray(r.ee_position, float) - BASE).round(4).tolist()
    d["grip"] = float(r.gripper_open_fraction)
    for k in ("gripper0_finger_joint1_tip", "gripper0_finger_joint2_tip", "gripper0_eef", "gripper0_right_gripper",
              "akita_black_bowl_1"):
        p = _pos(world, k)
        d[k] = None if p is None else p.round(4).tolist()
    hb = world.held_body()
    d["held"] = None if hb is None else hb.name
    return d


CHECKPOINTS = [Checkpoint(name="bowl_held", subgraph="grasp_bowl", predicate=_pred, diagnostics_fn=_diag,
                          rationale="akita_black_bowl_1 is in gripper contact after close", validate=True)]
