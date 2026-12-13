"""DSRL step 2: pretrain the cue-blind flow action-chunk policy pi(a_{t:t+H} | obs, t/T_att) on oracle demos
(icl/collect_demos.py). Same model / CFM loss / EMA / cosine schedule as ManiSkill train_flow_clutter.py; LoLip off by
default (on PickClutter LoLip x50 capped steerability; the no-LoLip flow was the one that worked).
Pure PyTorch (no Isaac); rollout eval is icl/eval_flow.py.

python icl/train_flow.py --seed 0
Outputs: output/icl/runs/<name>/ (config.json, metrics.jsonl, loss.png, checkpoints/{last,final}.pt)
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from icl.flow_policy import FlowPolicy  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def git_commit():
    import subprocess
    return subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=None, help="default output/icl/data/fruits_demos_s{seed}.npz")
    p.add_argument("--iters", type=int, default=60000)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--flow_steps", type=int, default=10)
    p.add_argument("--H", type=int, default=0, help="rebuild chunks of this length from the per-step labels (0: as stored)")
    p.add_argument("--lolip_w", type=float, default=0.0)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--val_every", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default=None)
    a = p.parse_args()
    a.name = a.name or f"flow-fruits-s{a.seed}"
    a.data = a.data or os.path.join(ROOT, "output", "icl", "data", f"fruits_demos_s{a.seed}.npz")
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    run = os.path.join(ROOT, "output", "icl", "runs", a.name)
    os.makedirs(os.path.join(run, "checkpoints"), exist_ok=True)
    with open(os.path.join(run, "config.json"), "w") as f:
        json.dump(dict(vars(a), git_commit=git_commit()), f, indent=1)
    dev = torch.device("cuda")

    d = np.load(a.data)
    obs, tf, ch, val = (torch.from_numpy(d[k]) for k in ("obs", "t", "chunk", "val"))
    if a.H and a.H != ch.shape[1]:  # chunk[:, 0] is the step's own label; episodes are contiguous rows
        ep = d["ep"]
        act = ch[:, 0].numpy()
        start = np.r_[0, np.nonzero(np.diff(ep))[0] + 1]
        end = np.r_[start[1:], len(ep)]
        new = np.zeros((len(ep), a.H, act.shape[1]), np.float32)
        for s0, s1 in zip(start, end):
            for h in range(a.H):
                new[s0:s1, h] = act[np.minimum(np.arange(s0, s1) + h, s1 - 1)]
        ch = torch.from_numpy(new)
    obs, tf, ch = obs.to(dev), tf.to(dev), ch.to(dev)
    tr_i, va_i = (~val).nonzero().squeeze(1).to(dev), val.nonzero().squeeze(1).to(dev)
    H, A = ch.shape[1], ch.shape[2]
    print(f"data {a.data}: {len(tr_i)} train / {len(va_i)} val steps, chunk {H}x{A}, obs {obs.shape[1]}", flush=True)
    kw = dict(obs_dim=obs.shape[1], act_dim=A, H=H, hidden=a.hidden, blocks=a.blocks, steps=a.flow_steps)
    flow = FlowPolicy(**kw).to(dev)
    flow.obs_mean.copy_(obs[tr_i].mean(0))
    flow.obs_std.copy_(obs[tr_i].std(0).clamp(min=1e-3))
    ema = copy.deepcopy(flow).requires_grad_(False)
    opt = torch.optim.AdamW(flow.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters)

    def save(name):
        torch.save(dict(model=flow.state_dict(), ema=ema.state_dict(), kw=kw, args=vars(a), T_att=int(d["T_att"])),
                   os.path.join(run, "checkpoints", name))

    hist = {"train_cfm": [], "val_cfm": []}
    acc, nacc = 0.0, 0
    t0 = time.time()
    mf = open(os.path.join(run, "metrics.jsonl"), "a")
    for it in range(1, a.iters + 1):
        j = tr_i[torch.randint(0, len(tr_i), (a.batch,), device=dev)]
        cfm, pen, _ = flow.cfm_loss(obs[j], tf[j], ch[j], a.lolip_w)
        loss = cfm + a.lolip_w * pen
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(flow.parameters(), a.clip)
        opt.step()
        sched.step()
        with torch.no_grad():
            for pe, pf in zip(ema.parameters(), flow.parameters()):
                pe.lerp_(pf, 1 - a.ema)
        acc += cfm.item()
        nacc += 1
        if it % a.val_every == 0:
            with torch.no_grad():
                vc = 0.0
                for _ in range(8):
                    j = va_i[torch.randint(0, len(va_i), (a.batch,), device=dev)]
                    vc += ema.cfm_loss(obs[j], tf[j], ch[j])[0].item() / 8
            m = dict(it=it, train_cfm=acc / nacc, val_cfm=vc, grad_norm=float(gn), lr=sched.get_last_lr()[0],
                     time=time.time() - t0)
            acc, nacc = 0.0, 0
            hist["train_cfm"].append((it, m["train_cfm"]))
            hist["val_cfm"].append((it, vc))
            mf.write(json.dumps(m) + "\n")
            mf.flush()
            print(f"it {it} cfm {m['train_cfm']:.4f}/{vc:.4f} gn {float(gn):.2f} ({m['time']:.0f}s)", flush=True)
            save("last.pt")
    save("final.pt")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for k, c in (("train_cfm", "#124690"), ("val_cfm", "#B84A0A")):
        ax.plot(*zip(*hist[k]), label=k, color=c)
    ax.set_yscale("log")
    ax.set_xlabel("iteration")
    ax.set_title("CFM loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(run, "loss.png"), dpi=120)
    print("done", flush=True)


if __name__ == "__main__":
    main()
