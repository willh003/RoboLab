"""Behaviour-cloning warm start for the DSRL noise policy (pure torch, no Isaac).

DSRL from scratch (icl/dsrl.py, w ~ N(mean, 1) per chunk) stayed at the random-noise floor (perf@1 ~ .05) for 5M steps.
The flow is fully steerable (best-of-64 w: .93 success), so good w exist; this finds them offline:
  (--mode decode, default) train the actor so flow.sample(obs, t, actor w) matches the demo chunk, backpropagating
  through the frozen 10-step Euler sampler (+ small ||w||^2), which avoids the w-label ambiguity of:
  (--mode invert)
  1. invert each demo chunk through the frozen flow (fixed-point backward Euler, the exact inverse of the sampler's
     forward Euler steps): w* = flow^-1(chunk | obs, t/T_att), clipped to noise_max;
  2. regress the actor mean onto w* given [flow cond, CueMLP(clean train-split command for the demo's target),
     history features]. History: k ~ U{0..K-1} earlier attempts, each a failure token (timeout or a wrong fruit placed),
     so the init keeps following the cue on later attempts.
Only enc / hist / actor are trained (critic, probe, logstd stay at init). dsrl.py --init <out> loads it.

.venv/bin/python -u icl/bc_init.py [--seed 0]  -> output/icl/runs/bc-init-fruits[-hist|-markov]-s{seed}/
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from icl.agent import DSRLAgent  # noqa: E402
from icl.flow_policy import load_flow  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p = argparse.ArgumentParser()
p.add_argument("--seed", type=int, default=0)
p.add_argument("--hist", action=argparse.BooleanOptionalAction, default=True)
p.add_argument("--K", type=int, default=4)
p.add_argument("--noise_max", type=float, default=2.0)
p.add_argument("--iters", type=int, default=20000)
p.add_argument("--batch", type=int, default=4096)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--fp_iters", type=int, default=8, help="fixed-point iterations per inverse Euler step")
p.add_argument("--name", default=None)
p.add_argument("--mode", default="decode", choices=["decode", "invert", "steered"],
               help="decode: loss on flow.sample(obs, actor w) vs demo chunk (backprop through the frozen sampler); "
                    "invert: MSE of actor w vs inverted demo noise (ambiguous: many w decode to the same chunk); "
                    "steered: MSE of actor w vs closed-loop oracle-steered w labels (icl/collect_steered.py)")
p.add_argument("--w_reg", type=float, default=1e-3, help="decode mode: ||w||^2 weight (keeps w near the prior)")
args = p.parse_args()

N_OBJ, TD = 6, 8


@torch.no_grad()
def invert(flow, obs, tfrac, x1, fp_iters):
    c = flow.cond(obs, tfrac)
    x = x1.clone()
    n = flow.steps
    for i in reversed(range(n)):
        s = torch.full((len(x),), i / n, device=x.device)
        y = x.clone()
        for _ in range(fp_iters):  # solve x_i + v(x_i, s_i) / n = x_{i+1}
            y = x - flow.v(y, s, c) / n
        x = y
    return x


def invert_all(flow, obs, tfr, x1, t0):
    W = torch.empty_like(x1)
    for i in range(0, len(x1), 65536):
        W[i:i + 65536] = invert(flow, obs[i:i + 65536], tfr[i:i + 65536], x1[i:i + 65536], args.fp_iters)
    with torch.no_grad():
        rec = torch.cat([flow.sample(obs[i:i + 65536], tfr[i:i + 65536], W[i:i + 65536])
                         for i in range(0, len(x1), 65536)])
        Wc = W.clamp(-args.noise_max, args.noise_max)
        rec_c = torch.cat([flow.sample(obs[i:i + 65536], tfr[i:i + 65536], Wc[i:i + 65536])
                           for i in range(0, len(x1), 65536)])
    inv = dict(rec_err=(rec - x1).abs().mean().item(), rec_err_clipped=(rec_c - x1).abs().mean().item(),
               grip_agree_clipped=((rec_c[..., 6] > 0) == (x1[..., 6] > 0)).float().mean().item(),
               w_std=W.std().item(), frac_clipped=(W.abs() > args.noise_max).float().mean().item(),
               seconds=time.time() - t0)
    print("inversion", json.dumps(inv), flush=True)
    return Wc.flatten(1), inv


def fake_hist(tgt, K, gen):
    """k ~ U{0..K-1} failed earlier attempts: tokens [placed one-hot (6) | timeout | success=0]."""
    m = len(tgt)
    k = torch.randint(0, K, (m,), device=tgt.device, generator=gen)
    tok = torch.zeros(m, K, TD, device=tgt.device)
    for j in range(K):
        on = j < k
        timeout = torch.rand(m, device=tgt.device, generator=gen) < 0.7
        wrong = (tgt + torch.randint(1, N_OBJ, (m,), device=tgt.device, generator=gen)) % N_OBJ
        tok[:, j, :N_OBJ] = F.one_hot(wrong, N_OBJ).float() * (on & ~timeout)[:, None].float()
        tok[:, j, N_OBJ] = (on & timeout).float()
    return tok, k


def main():
    dev = torch.device("cuda")
    torch.manual_seed(args.seed)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    name = args.name or f"bc-init-fruits-{'hist' if args.hist else 'markov'}{dict(invert='-inv', steered='-steer').get(args.mode, '')}-s{args.seed}"
    run = os.path.join(ROOT, "output", "icl", "runs", name)
    os.makedirs(run, exist_ok=True)
    commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    with open(os.path.join(run, "config.json"), "w") as f:
        json.dump(dict(vars(args), git_commit=commit), f, indent=1)

    fpath = os.path.join(ROOT, "output", "icl", "runs", f"flow-fruits-s{args.seed}", "checkpoints", "final.pt")
    flow = load_flow(fpath, dev)
    T_att = torch.load(fpath, map_location="cpu", weights_only=False).get("T_att", 200)
    data = "steered" if args.mode == "steered" else "demos"
    d = np.load(os.path.join(ROOT, "output", "icl", "data", f"fruits_{data}_s{args.seed}.npz"))
    obs = torch.tensor(d["obs"], device=dev, dtype=torch.float32)
    tfr = torch.tensor(d["t"], device=dev, dtype=torch.float32) / T_att
    if args.mode == "steered":  # x1 := the label's decoded chunk (for the val action metrics)
        Wl = torch.tensor(d["w"], device=dev, dtype=torch.float32).view(-1, flow.H, flow.act_dim)
        with torch.no_grad():
            x1 = torch.cat([flow.sample(obs[i:i + 65536], tfr[i:i + 65536], Wl[i:i + 65536])
                            for i in range(0, len(obs), 65536)])
    else:
        x1 = torch.tensor(d["chunk"], device=dev, dtype=torch.float32)
    tgt = torch.tensor(d["tgt"], device=dev, dtype=torch.long)
    val = torch.tensor(d["val"], device=dev, dtype=torch.bool)
    bank = torch.load(os.path.join(ROOT, "output", "icl", "data", "cues.pt"), weights_only=False)
    cue_e, cue_y = bank["train"]["emb"].to(dev), bank["train"]["y"].to(dev)
    by_fruit = [torch.nonzero(cue_y == j).squeeze(1) for j in range(N_OBJ)]

    # 1. w labels
    t0 = time.time()
    if args.mode == "steered":
        W, inv = Wl.flatten(1), dict(labels=len(Wl), w_std=Wl.std().item())
    else:
        W, inv = invert_all(flow, obs, tfr, x1, t0)

    # 2. regress
    agent = DSRLAgent(flow, cue_e.shape[1], N_OBJ, TD, args.K, args.hist, args.noise_max).to(dev)
    params = list(agent.enc.parameters()) + list(agent.actor.parameters()) + \
        (list(agent.hist.parameters()) if args.hist else [])
    opt = torch.optim.Adam(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.iters)
    tr_idx, va_idx = torch.nonzero(~val).squeeze(1), torch.nonzero(val).squeeze(1)

    def batch(idx):
        g = tgt[idx]
        # a random clean train-split command for each sample's target fruit
        cnt = torch.tensor([len(b) for b in by_fruit], device=dev)
        off = torch.cumsum(torch.cat([torch.zeros(1, device=dev, dtype=torch.long), cnt[:-1]]), 0)
        order = torch.cat(by_fruit)
        r = (torch.rand(len(g), device=dev, generator=gen) * cnt[g]).long()
        pick = order[off[g] + r]
        tok, k = fake_hist(g, args.K, gen)
        mean, _ = agent.w_mean(obs[idx], tfr[idx], cue_e[pick], tok, k)
        return mean

    log = open(os.path.join(run, "metrics.jsonl"), "w")
    t0 = time.time()
    for it in range(1, args.iters + 1):
        idx = tr_idx[torch.randint(0, len(tr_idx), (args.batch,), device=dev, generator=gen)]
        m = batch(idx)
        if args.mode == "decode":
            a = agent.decode(obs[idx], tfr[idx], m)
            loss = F.mse_loss(a, x1[idx]) + args.w_reg * (m ** 2).mean()
        else:
            loss = F.mse_loss(m, W[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if it % 1000 == 0 or it == args.iters:
            with torch.no_grad():
                vi = va_idx[torch.randint(0, len(va_idx), (8192,), device=dev, generator=gen)]
                m = batch(vi)
                vl = F.mse_loss(m, W[vi]).item()
                a = flow.sample(obs[vi], tfr[vi], m.view(-1, flow.H, flow.act_dim))
                aerr = (a - x1[vi]).abs().mean().item()
                g_ok = ((a[..., 6] > 0) == (x1[vi][..., 6] > 0)).float().mean().item()
            rec = dict(iter=it, loss=loss.item(), val_w_mse=vl, val_act_l1=aerr, val_grip_agree=g_ok,
                       sec=time.time() - t0)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(rec, flush=True)
    torch.save(dict(agent={k: v for k, v in agent.state_dict().items()
                           if not k.startswith(("critic", "probe", "logstd"))},
                    inversion=inv, args=vars(args)), os.path.join(run, "bc.pt"))
    with open(os.path.join(run, "results.json"), "w") as f:
        json.dump(dict(inversion=inv, final=rec), f, indent=1)
    print("saved", os.path.join(run, "bc.pt"), flush=True)


if __name__ == "__main__":
    main()
