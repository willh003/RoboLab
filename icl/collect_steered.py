"""Closed-loop noise labels for the DSRL warm start: oracle-steered rollouts of the frozen flow.

Per chunk decision draw M candidate w ~ N(0, I) (plus w = 0), decode each, and keep the one minimising
  ||first action - oracle action|| + lam * ||w||^2 / dim
(the norm term breaks the many-w-per-action ambiguity towards the prior mode, so the labels are a learnable function).
Single attempts from fresh random layouts and targets; only successful attempts are kept. Saves each round to
output/icl/data/fruits_steered_s{seed}_parts/ (relaunch resumes), then merges into output/icl/data/fruits_steered_s{seed}.npz: obs, t, w (H*A), tgt, ep, val (10% of episodes).

setsid nohup icl/launch_retry.sh output/icl/logs/steered_s0.log .venv/bin/python -u icl/collect_steered.py --headless
"""
import argparse
import os
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--flow", default=None)
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--rounds", type=int, default=40)
parser.add_argument("--M", type=int, default=64)
parser.add_argument("--lam", type=float, default=0.02)
parser.add_argument("--seed", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from icl.attempts import N_OBJ, FruitsAttempts  # noqa: E402
from icl.env import make_env, sample_layout  # noqa: E402
from icl.flow_policy import load_flow  # noqa: E402
from icl.scripted import Oracle  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dev = torch.device("cuda")
fpath = args.flow or os.path.join(ROOT, "output", "icl", "runs", f"flow-fruits-s{args.seed}", "checkpoints", "final.pt")
flow = load_flow(fpath, dev)
T_att = torch.load(fpath, map_location="cpu", weights_only=False).get("T_att", 200)
torch.manual_seed(args.seed)
env, _ = make_env(args.num_envs, substeps=8, seed=args.seed)
n, H, A, M = args.num_envs, flow.H, flow.act_dim, args.M
E = FruitsAttempts(env, T_att=T_att, seed=args.seed)
oracle = Oracle(env, E.geo)
ids = torch.arange(n, device=dev)
print("STARTED", flush=True)

parts = os.path.join(ROOT, "output", "icl", "data", f"fruits_steered_s{args.seed}_parts")
os.makedirs(parts, exist_ok=True)  # one file per round: crash-safe, and a relaunch skips finished rounds
t0 = time.time()
with torch.no_grad():
    for rnd in range(args.rounds):
        part = os.path.join(parts, f"round_{rnd:03d}.pt")
        if os.path.exists(part):
            continue
        torch.manual_seed(args.seed * 100003 + rnd)  # per-round randomness, independent of resumes
        xy, yaw = sample_layout(n, torch.Generator().manual_seed(args.seed * 100003 + rnd))
        E.new_episode(ids, xy, yaw)
        tgt = torch.randint(0, N_OBJ, (n,), device=dev)
        oracle.reset(ids, tgt)
        rec_o, rec_t, rec_w, rec_live = [], [], [], []
        buf = torch.zeros(n, H, A, device=dev)
        hit = torch.full((n,), -2, dtype=torch.long, device=dev)
        active = torch.ones(n, dtype=torch.bool, device=dev)
        for step in range(T_att):
            oa = oracle.act()
            if step % H == 0:
                obs, tf = E.obs(), E.t_frac()
                w = torch.randn(n, M, H, A, device=dev)
                w[:, 0] = 0
                cand = flow.sample(obs.repeat_interleave(M, 0), tf.repeat_interleave(M, 0), w.view(n * M, H, A)).view(n, M, H, A)
                score = (cand[:, :, 0] - oa[:, None]).norm(dim=-1) + args.lam * (w ** 2).flatten(2).mean(-1)
                best = score.argmin(1)
                buf = cand[ids, best]
                rec_o.append(obs.clone()), rec_t.append(E.t.clone()), rec_w.append(w[ids, best].flatten(1))
                rec_live.append(active.clone())
            o = E.step(buf[:, step % H])
            newly = active & o["ended"]
            hit = torch.where(newly, o["hit"], hit)
            active &= ~o["ended"]
            if not active.any():
                break
        ok = hit == tgt
        live = torch.stack(rec_live)  # (D, n): decision taken while the attempt was running
        keep = live & ok[None]
        D = len(rec_o)
        epi = (rnd * n + ids)[None].expand(D, n)
        rec = {k: v[keep].cpu() for k, v in (("obs", torch.stack(rec_o)), ("t", torch.stack(rec_t)),
                                               ("w", torch.stack(rec_w)), ("tgt", tgt[None].expand(D, n)), ("ep", epi))}
        rec.update(n_ep=n, n_succ=int(ok.sum()))
        torch.save(rec, part + ".tmp")
        os.replace(part + ".tmp", part)
        print(f"round {rnd + 1}/{args.rounds} success {ok.float().mean():.3f} labels {int(keep.sum())} "
              f"{time.time() - t0:.0f}s", flush=True)

recs = [torch.load(os.path.join(parts, f"round_{r:03d}.pt")) for r in range(args.rounds)]
d = {k: torch.cat([r[k] for r in recs]).numpy() for k in ("obs", "t", "w", "tgt", "ep")}
n_ep, n_succ = sum(r["n_ep"] for r in recs), sum(r["n_succ"] for r in recs)
rng = np.random.default_rng(args.seed)
val_eps = rng.choice(np.unique(d["ep"]), size=max(1, len(np.unique(d["ep"])) // 10), replace=False)
d["val"] = np.isin(d["ep"], val_eps)
path = os.path.join(ROOT, "output", "icl", "data", f"fruits_steered_s{args.seed}.npz")
np.savez_compressed(path, **d, M=M, lam=args.lam, T_att=T_att, success_rate=n_succ / n_ep)
print(f"saved {path}: {len(d['obs'])} labels from {n_succ}/{n_ep} successful episodes; w std {d['w'].std():.3f}", flush=True)
sys.stdout.flush()
os._exit(0)
