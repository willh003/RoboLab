"""cProfile env.step() of the camera-free fruits env to find per-step overhead.

python -u icl/profile_step.py --num_envs 64 --headless
"""
import argparse
import cProfile
import os
import pstats
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=50)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from icl.env import make_env  # noqa: E402

env, _ = make_env(args.num_envs)
u = env.unwrapped
env.reset()
a = torch.zeros(args.num_envs, 7, device=u.device)
for _ in range(10):
    env.step(a)
print("wrapper chain:", type(env), "->", type(u))
print("sim render_interval", u.cfg.sim.render_interval, "decimation", u.cfg.decimation,
      "has_rtx_sensors", u.sim.has_rtx_sensors(), "has_gui", u.sim.has_gui())
print("recorder terms:", list(getattr(u.recorder_manager, "active_terms", [])))
print("sensors:", list(u.scene.sensors.keys()))
pr = cProfile.Profile()
pr.enable()
for _ in range(args.steps):
    env.step(a)
torch.cuda.synchronize()
pr.disable()
pstats.Stats(pr).sort_stats("cumulative").print_stats(45)
sys.stdout.flush()
app.close()
