"""DSRL step 2b: roll out the pretrained cue-blind flow in sim + steerability diagnostic (mirrors ManiSkill
train_flow_clutter.eval_flow and diag_flow.py).

Envs come in groups of --group sharing one start layout. Single attempts (T_att from the checkpoint); a new chunk is
sampled every H steps (open loop within a chunk). Modes:
  random   : w ~ N(0, I) per chunk. Reports place rate (any fruit in bin), distribution of placed fruits (entropy),
             success w.r.t. a random target (~ place rate / 6), and distinct fruits placed per start layout.
  fixed    : one w ~ N(0, I) per attempt, reused for every chunk (no mode switching between chunks).
  zero     : w = 0 per chunk.
  steered  : oracle steering. Per chunk, draw M candidate w's and keep the one whose first action is closest to the
             scripted oracle's action for a random target; success = target placed. Upper bound on what a noise
             policy can get out of this flow.

OMNI_KIT_ACCEPT_EULA=YES python -u icl/eval_flow.py --headless --ckpt output/icl/runs/flow-fruits-s0/checkpoints/final.pt
"""
import argparse
import json
import os
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", required=True)
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--group", type=int, default=16)
parser.add_argument("--modes", default="random,fixed,zero,steered")
parser.add_argument("--M", type=int, default=16, help="candidate w's per chunk for oracle steering")
parser.add_argument("--seed", type=int, default=123)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from icl.attempts import N_OBJ, FruitsAttempts  # noqa: E402
from icl.env import FRUITS, make_env, sample_layout  # noqa: E402
from icl.flow_policy import load_flow  # noqa: E402
from icl.scripted import Oracle  # noqa: E402

dev = torch.device("cuda")
ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
flow = load_flow(args.ckpt, dev)
T_att = ck.get("T_att", 200)
torch.manual_seed(args.seed)

env, _ = make_env(args.num_envs, substeps=8, seed=args.seed)
n = args.num_envs
E = FruitsAttempts(env, T_att=T_att, seed=args.seed)
oracle = Oracle(env, E.geo)
ids = torch.arange(n, device=dev)
print("STARTED", flush=True)


@torch.no_grad()
def episode(mode, layout_gen):
    g = args.group
    xy, yaw = sample_layout(n // g, layout_gen)
    E.new_episode(ids, xy.repeat_interleave(g, 0), yaw.repeat_interleave(g, 0))
    tgt = torch.randint(0, N_OBJ, (n,), device=dev)
    oracle.reset(ids, tgt)
    H = flow.H
    w_fixed = torch.randn(n, H, 7, device=dev)
    buf = torch.zeros(n, H, 7, device=dev)
    hit = torch.full((n,), -2, dtype=torch.long, device=dev)
    active = torch.ones(n, dtype=torch.bool, device=dev)
    for step in range(T_att):
        oa = oracle.act()  # keeps the oracle's phase machine in sync with the state
        if step % H == 0:
            obs, tf = E.obs(), E.t_frac()
            if mode == "random":
                buf = flow.sample(obs, tf)
            elif mode == "fixed":  # one w per attempt, reused for every chunk
                buf = flow.sample(obs, tf, w=w_fixed)
            elif mode == "zero":
                buf = flow.sample(obs, tf, w=torch.zeros(n, H, 7, device=dev))
            else:
                M = args.M
                cand = flow.sample(obs.repeat_interleave(M, 0), tf.repeat_interleave(M, 0)).view(n, M, H, 7)
                dist = (cand[:, :, 0] - oa[:, None]).norm(dim=-1)
                buf = cand[torch.arange(n, device=dev), dist.argmin(1)]
        o = E.step(buf[:, step % H])
        newly = active & o["ended"]
        hit = torch.where(newly, o["hit"], hit)
        active &= ~o["ended"]
        if not active.any():
            break
    placed = hit >= 0
    dist = torch.bincount(hit[placed], minlength=N_OBJ).float()
    dist = dist / dist.sum().clamp(min=1)
    ent = -(dist * dist.clamp(min=1e-9).log()).sum() / np.log(N_OBJ)
    distinct = np.mean([len(set(h[h >= 0].tolist())) for h in hit.view(-1, g)])
    return dict(place_rate=placed.float().mean().item(), success=(hit == tgt).float().mean().item(),
                placed_dist={f: round(v, 3) for f, v in zip(FRUITS, dist.tolist())}, placed_entropy=ent.item(),
                distinct_per_layout=float(distinct), steps=step + 1)


res = {}
for mode in args.modes.split(","):
    t0 = time.time()
    r = episode(mode, torch.Generator().manual_seed(args.seed))
    r["time_s"] = time.time() - t0
    res[mode] = r
    print(mode, json.dumps(r), flush=True)
out = os.path.join(os.path.dirname(os.path.dirname(args.ckpt)), "eval_flow.json")
with open(out, "w") as f:
    json.dump(dict(ckpt=args.ckpt, num_envs=n, group=args.group, M=args.M, results=res), f, indent=1)
print("saved", out, flush=True)
sys.stdout.flush()
os._exit(0)
