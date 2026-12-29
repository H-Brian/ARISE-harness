import numpy as np


def diag(world):
    out = {}
    try:
        b = world.body("wine_bottle_1")
        out["bottle_pos"] = np.round(np.asarray(b.position), 4).tolist()
        out["bottle_quat"] = np.round(np.asarray(b.quaternion_wxyz), 4).tolist()
        out["bottle_contacts"] = sorted(b.contacts)
        q = np.asarray(b.quaternion_wxyz)
        w, x, y, z = q
        # bottle axis (local z) in world
        ax = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
        out["bottle_axis"] = np.round(ax, 3).tolist()
    except Exception as e:  # noqa
        out["bottle_err"] = repr(e)
    try:
        r = world.body("wine_rack_1")
        out["rack_pos"] = np.round(np.asarray(r.position), 4).tolist()
        out["region_center"] = np.round(np.asarray(r.position) + np.array([0.0, 0.08, 0.2175]), 4).tolist()
    except Exception as e:  # noqa
        out["rack_err"] = repr(e)
    try:
        rb = world.robot()
        out["robot"] = repr(rb)[:300]
    except Exception as e:  # noqa
        out["robot_err"] = repr(e)
    return out


from gap.runtime.verify import Checkpoint as _Checkpoint
CHECKPOINTS = [_Checkpoint(name="bottle_held_and_lifted", subgraph="grasp", predicate=lambda world: world.body('wine_bottle_1').is_grasped() and world.body('wine_bottle_1').position[2] > 0.05, diagnostics_fn=diag,
                           rationale="the neck is between the jaws and the bottle has left the table", validate=True, weight=1.0)]
