"""Throughput + sanity check of the camera-free fruits env.

python icl/bench_env.py --num_envs 64 --steps 200 --headless
Prints control steps/s (env-steps summed over envs), GPU/CPU memory, and whether the fruits
settle on the table after layout randomization.
"""
import argparse
import os
import resource
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=200)
parser.add_argument("--substeps", type=int, default=8)
parser.add_argument("--full", action="store_true", help="keep all RoboLab sensors/recorders")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import sys  # noqa: E402

import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from icl.env import FRUITS, make_env, object_poses, randomize_layout  # noqa: E402

env, env_cfg = make_env(args.num_envs, substeps=args.substeps, lean=not args.full)
print("sensors:", list(env.unwrapped.scene.sensors.keys()))
u = env.unwrapped
print("action space", env.action_space, "obs keys", list(env.observation_space.spaces.keys()))
env.reset()
ids = torch.arange(args.num_envs, device=u.device)
randomize_layout(u, ids, torch.Generator().manual_seed(0))

zero = torch.zeros(args.num_envs, 7, device=u.device)
for _ in range(30):  # settle
    env.step(zero)
p = object_poses(u)
print("fruit z after settle (min/mean/max):", p[..., 2].min().item(), p[..., 2].mean().item(), p[..., 2].max().item())
fallen = (p[..., 2] < -0.1).any(dim=1).nonzero().flatten().tolist()
print(f"envs with a fallen fruit: {len(fallen)}/{args.num_envs}; first {fallen[:10]} last {fallen[-10:]}")
print("per-fruit mean xy:", {n: [round(v, 3) for v in p[:, i, :2].mean(0).tolist()] for i, n in enumerate(FRUITS)})

torch.cuda.synchronize()
t0 = time.time()
for _ in range(args.steps):
    a = torch.randn(args.num_envs, 7, device=u.device) * 0.02
    env.step(a)
torch.cuda.synchronize()
dt = time.time() - t0
print(f"RESULT num_envs={args.num_envs} substeps={args.substeps} lean={not args.full} control steps/s per env={args.steps/dt:.1f} "
      f"total env-steps/s={args.num_envs*args.steps/dt:.0f} "
      f"gpu_peak_gb={torch.cuda.max_memory_allocated()/1e9:.2f} "
      f"rss_gb={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f}")
sys.stdout.flush()
os._exit(0)  # Kit shutdown can hang for minutes; results are already printed
