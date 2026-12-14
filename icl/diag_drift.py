"""Diagnostic: does the sim degrade within one process (slower steps, lower success)?

Long runs slowed ~2x within a process and recovered on restart; oracle-steered collection success fell .92 -> .65 over
24 rounds. Here every round replays the SAME layouts and targets with the scripted oracle (no flow), so any drift is the
sim's. Per round: success, ms per env.step, and how far the episode start state is from round 1's
(robot joints, fruit poses, every other rigid object), plus how much the scene moves in 5 zero-action steps right after
the restore (interpenetration / stored velocities would show up there), GPU memory and process RSS.

setsid nohup icl/launch_retry.sh output/icl/logs/diag_drift.log .venv/bin/python -u icl/diag_drift.py --headless
"""
import argparse
import json
import os
import resource
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--rounds", type=int, default=30)
parser.add_argument("--T", type=int, default=200)
parser.add_argument("--seed", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from icl.attempts import N_OBJ, FruitsAttempts  # noqa: E402
from icl.env import make_env, sample_layout  # noqa: E402
from icl.restore import get_state  # noqa: E402
from icl.scripted import Oracle  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dev = torch.device("cuda")
env, _ = make_env(args.num_envs, substeps=8, seed=args.seed)
n = args.num_envs
E = FruitsAttempts(env, T_att=args.T, seed=args.seed)
oracle = Oracle(env, E.geo)
ids = torch.arange(n, device=dev)
xy, yaw = sample_layout(n, torch.Generator().manual_seed(123))
tgt = torch.randint(0, N_OBJ, (n,), generator=torch.Generator().manual_seed(456)).to(dev)
print("STARTED", flush=True)
for name, obj in env.scene.rigid_objects.items():
    rp = getattr(obj.cfg.spawn, "rigid_props", None)
    print(f"rigid {name}: kinematic={getattr(rp, 'kinematic_enabled', None)} "
          f"disable_gravity={getattr(rp, 'disable_gravity', None)} mass={obj.root_physx_view.get_masses()[0].sum().item():.3f}",
          flush=True)


def flat(st):
    return {f"{k}/{a}/{f}": t.clone() for k, v in st.items() for a, d in v.items() for f, t in d.items()}


ref = None
tag = os.environ.get("DIAG_TAG", "")
out = open(os.path.join(ROOT, "output", "icl", "logs", f"diag_drift{tag}.jsonl"), "w")
with torch.no_grad():
    for rnd in range(args.rounds):
        E.new_episode(ids, xy, yaw)
        s0 = flat(get_state(env))
        if ref is None:
            ref = s0
        dev_start = {k: (s0[k] - ref[k]).abs().max().item() for k in s0 if "vel" not in k}
        vel_start = {k: s0[k].abs().max().item() for k in s0 if "vel" in k}
        # 5 zero-action steps right after the restore: how much does anything move?
        zero = torch.zeros(n, 7, device=dev)
        zero[:, 6] = -1
        E.new_episode(ids, xy, yaw)
        for _ in range(5):
            env.step(zero)
        s5 = flat(get_state(env))
        settle_move = {}
        for k in s0:
            if "root_pose" in k:  # position (m) and rotation angle (rad; sign-invariant) separately
                settle_move[k.replace("root_pose", "pos")] = (s5[k][:, :3] - s0[k][:, :3]).norm(dim=1).max().item()
                dot = (s5[k][:, 3:] * s0[k][:, 3:]).sum(1).abs().clamp(max=1)
                settle_move[k.replace("root_pose", "rot")] = (2 * torch.acos(dot)).max().item()
            elif "joint_position" in k:
                settle_move[k] = (s5[k] - s0[k]).abs().max().item()
        # the oracle episode from the same start
        E.new_episode(ids, xy, yaw)
        oracle.reset(ids, tgt)
        hit = torch.full((n,), -2, dtype=torch.long, device=dev)
        active = torch.ones(n, dtype=torch.bool, device=dev)
        torch.cuda.synchronize()
        t0 = time.time()
        for step in range(args.T):
            o = E.step(oracle.act())
            hit = torch.where(active & o["ended"], o["hit"], hit)
            active &= ~o["ended"]
        torch.cuda.synchronize()
        ms = (time.time() - t0) / args.T * 1000
        rec = dict(round=rnd + 1, success=(hit == tgt).float().mean().item(), timeout=(hit == -1).float().mean().item(),
                   ms_per_step=ms, gpu_mem_gb=torch.cuda.memory_allocated() / 1e9,
                   rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
                   start_dev_max=max(dev_start.values()), start_dev=dev_start, start_vel_max=vel_start,
                   settle_move_max=max(settle_move.values()), settle_move=settle_move)
        out.write(json.dumps(rec) + "\n")
        out.flush()
        worst = max(settle_move, key=settle_move.get)
        print(f"round {rnd + 1} success {rec['success']:.3f} timeout {rec['timeout']:.3f} ms/step {ms:.1f} "
              f"start_dev {rec['start_dev_max']:.2e} settle_move {rec['settle_move_max']:.2e} ({worst}) "
              f"maxrss {rec['rss_gb']:.2f}GB", flush=True)
sys.stdout.flush()
os._exit(0)
