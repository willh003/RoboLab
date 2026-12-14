"""Single-scene task for the DSRL in-context search experiments.

The target object is not part of the task: it is a hidden per-episode variable managed by
icl/env.py, which also computes success. The task only defines the scene and a timeout.
"""
import os
from dataclasses import dataclass

import isaaclab.envs.mdp as mdp
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from robolab.core.scenes.utils import import_scene
from robolab.core.task.task import Task

FRUITS = ["lemon", "lime", "orange", "avocado", "red_onion", "apple"]
CONTAINER = "grey_bin"


@configclass
class FruitsBinTerminations:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@dataclass
class FruitsBinTask(Task):
    contact_object_list = [*FRUITS, CONTAINER, "table"]
    # The table (24 kg) and bin are dynamic in RoboLab's scene. Over repeated state restores they start drifting / flying
    # off in some envs, success drops and step time grows ~2x within a process (icl/diag_drift.py). The _static
    # variant marks both kinematic (default; ICL_STATIC=0 for the original).
    scene = import_scene("icl_fruits_bin_static.usda" if os.environ.get("ICL_STATIC", "1") == "1" else "icl_fruits_bin.usda",
                         contact_object_list)
    terminations = FruitsBinTerminations
    instruction = {"default": "Put the target fruit in the grey bin"}
    episode_length_s: int = 3600  # attempts are timed by the wrapper, not by Isaac Lab
    attributes = ["semantics"]
