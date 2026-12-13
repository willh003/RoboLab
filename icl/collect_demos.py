"""DSRL step 1: oracle demos for the cue-blind flow policy (mirrors ManiSkill collect_flow_demos_clutter.py).

Single-attempt episodes, each with a uniformly random target independent of the layout, so every state is paired with
grasps of every fruit and the flow trained on (obs, t) alone is multimodal over the 6 fruits.
DART-style coverage: execute oracle + exec_noise * N(0, I) on the arm dims (normalised units), label with the clean
oracle action. Only successful episodes (target placed in the bin) are kept.
Per step: obs, t/T_att, action chunk (clean actions t..t+H-1, padded with the episode's last action), target, episode.
90/10 train/val split by episode.

OMNI_KIT_ACCEPT_EULA=YES python -u icl/collect_demos.py --headless --num_envs 256 --episodes 12000
"""
import argparse
import os
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--episodes", type=int, default=12000, help="successful episodes to keep")
parser.add_argument("--T_att", type=int, default=200)
parser.add_argument("--exec_noise", type=float, default=0.3)
parser.add_argument("--chunk", type=int, default=4)
parser.add_argument("--val_frac", type=float, default=0.1)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", default=None)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from icl.attempts import N_OBJ, FruitsAttempts  # noqa: E402
from icl.env import make_env  # noqa: E402
from icl.scripted import Oracle  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = args.out or os.path.join(ROOT, "output", "icl", "data", f"fruits_demos_s{args.seed}.npz")
os.makedirs(os.path.dirname(out), exist_ok=True)
torch.manual_seed(args.seed)

env, _ = make_env(args.num_envs, substeps=8, seed=args.seed)
n, dev = args.num_envs, env.device
E = FruitsAttempts(env, T_att=args.T_att, seed=args.seed + 1000)
oracle = Oracle(env, E.geo)
ids = torch.arange(n, device=dev)
oracle.reset(ids, torch.randint(0, N_OBJ, (n,), device=dev))
print("STARTED", flush=True)

ep_id = ids.clone()
next_id = n
rec = {k: [] for k in ("obs", "t", "act", "tgt", "ep")}
ep_ok, ep_len = {}, []
n_ok = n_done = 0
hit_hist = torch.zeros(N_OBJ + 1)
t0 = time.time()
with torch.no_grad():
    while n_ok < args.episodes:
        mean = oracle.act()
        rec["obs"].append(E.obs().cpu())
        rec["t"].append(E.t_frac().cpu())
        rec["act"].append(mean.cpu())
        rec["tgt"].append(oracle.target.cpu())
        rec["ep"].append(ep_id.cpu())
        a = mean.clone()
        a[:, :6] = (a[:, :6] + args.exec_noise * torch.randn_like(a[:, :6])).clamp(-1, 1)
        o = E.step(a)
        dn = o["ended"]
        if dn.any():
            di = dn.nonzero().squeeze(1)
            succ = o["hit"][di] == oracle.target[di]
            for e_, s_, l_ in zip(ep_id[di].tolist(), succ.tolist(), E.t[di].tolist()):
                ep_ok[e_] = s_
                if s_:
                    ep_len.append(l_)
            n_ok += int(succ.sum())
            n_done += len(di)
            hit_hist += torch.bincount(o["hit"][di].cpu() + 1, minlength=N_OBJ + 1).float()
            ep_id[di] = torch.arange(next_id, next_id + len(di), device=dev)
            next_id += len(di)
            E.new_episode(di)
            oracle.reset(di, torch.randint(0, N_OBJ, (len(di),), device=dev))
        if len(rec["obs"]) % 200 == 0:
            el = time.time() - t0
            print(f"steps/env {len(rec['obs'])} episodes {n_done} kept {n_ok} success {n_ok / max(1, n_done):.3f} "
                  f"({el:.0f}s, {n * len(rec['obs']) / el:.0f} env-steps/s)", flush=True)

print(f"done: {n_done} episodes, success rate {n_ok / n_done:.3f}; hit histogram (none, fruits) "
      f"{[round(v, 3) for v in (hit_hist / n_done).tolist()]}; successful episode length mean {np.mean(ep_len):.0f} "
      f"p50 {np.percentile(ep_len, 50):.0f} p95 {np.percentile(ep_len, 95):.0f} max {max(ep_len)}")

obs, t, act, tgt, ep = (torch.stack(rec[k], 1).flatten(0, 1).numpy() for k in ("obs", "t", "act", "tgt", "ep"))
keep = np.array([ep_ok.get(int(e), False) for e in ep])  # drops failed and unfinished episodes
obs, t, act, tgt, ep = obs[keep], t[keep], act[keep], tgt[keep], ep[keep]
start = np.r_[0, np.nonzero(np.diff(ep))[0] + 1]  # rows are env-major, so episodes are contiguous
end = np.r_[start[1:], len(ep)]
H = args.chunk
chunk = np.zeros((len(ep), H, act.shape[1]), np.float32)
for s0, s1 in zip(start, end):
    for h in range(H):
        chunk[s0:s1, h] = act[np.minimum(np.arange(s0, s1) + h, s1 - 1)]
rng = np.random.default_rng(args.seed)
eps = rng.permutation(np.unique(ep))[: args.episodes]
n_val = int(len(eps) * args.val_frac)
inset = np.isin(ep, eps)
is_val = np.isin(ep, eps[:n_val])
np.savez_compressed(out, obs=obs[inset].astype(np.float32), t=t[inset].astype(np.float32), chunk=chunk[inset],
                    tgt=tgt[inset].astype(np.int64), ep=ep[inset].astype(np.int64), val=is_val[inset],
                    exec_noise=args.exec_noise, T_att=args.T_att, success_rate=n_ok / n_done)
tg = tgt[inset]
sat = (np.abs(chunk[inset][..., :6]) > 0.999).mean()
print(f"saved {out}: {inset.sum()} steps, {len(eps)} episodes ({n_val} val); target fractions "
      f"{np.round(np.bincount(tg, minlength=N_OBJ) / len(tg), 3)}; arm action saturation {sat:.2f}")
sys.stdout.flush()
os._exit(0)
