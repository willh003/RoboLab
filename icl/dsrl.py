"""DSRL on the fruits-bin language-cue task, K forced attempts (port of ManiSkill dsrl_clutter.py).

Frozen base policy: the cue-blind flow pi(a_{t:t+H} | obs, t/T_att) (icl/train_flow.py). Learned: only the noise policy
pi(w | ...), w in R^{H x A}; executed chunk = flow.sample(obs, t, clip(w)).
  --no-hist  pi(w | s)      s = [flow cond (obs, t/T_att), CueMLP(frozen MiniLM embedding)]
  --hist     pi(w | s, h)   + [TFEnc(attempt tokens), k/K]
  --train_noise             corrupt(s): cue corruption alpha ~ U(0, 1) per meta-episode (--kernel noise | mask)
Variants: hist-corrupt (main), markov-corrupt (ablation), hist, markov. pi(w) Gaussian, mean ~0 and logstd 0 at init,
so it starts as the base flow. SMDP PPO over chunk decisions; asymmetric critic sees the true target. Deterministic
eval (w = mean) on clean train / test (held-out knowledge commands) / test_shift (other languages): perf@k.

setsid nohup icl/launch_retry.sh output/icl/logs/<name>.log .venv/bin/python -u icl/dsrl.py --headless --hist --train_noise ...
Outputs: output/icl/runs/<name>/ (config.json, metrics.jsonl, checkpoints/{last,final}.pt, results.json); resumes.
"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--flow", default=None, help="default output/icl/runs/flow-fruits-s{seed}/checkpoints/final.pt")
p.add_argument("--hist", action=argparse.BooleanOptionalAction, default=True)
p.add_argument("--train_noise", action=argparse.BooleanOptionalAction, default=True)
p.add_argument("--kernel", choices=["noise", "mask"], default="noise")
p.add_argument("--noise_max", type=float, default=2.0)
p.add_argument("--K", type=int, default=4)
p.add_argument("--num_envs", type=int, default=512)
p.add_argument("--num_steps", type=int, default=48, help="env steps per rollout")
p.add_argument("--total_timesteps", type=int, default=50_000_000)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--gamma", type=float, default=0.98)
p.add_argument("--gae_lambda", type=float, default=0.95)
p.add_argument("--update_epochs", type=int, default=4)
p.add_argument("--num_minibatches", type=int, default=8)
p.add_argument("--clip_coef", type=float, default=0.2)
p.add_argument("--vf_coef", type=float, default=0.5)
p.add_argument("--max_grad_norm", type=float, default=0.5)
p.add_argument("--target_kl", type=float, default=0.1)
p.add_argument("--shaping", type=float, default=1.0)
p.add_argument("--reward", default="diff", choices=["diff", "level"])
p.add_argument("--critic_warmup_iters", type=int, default=5)
p.add_argument("--eval_every", type=int, default=100)
p.add_argument("--eval_n", type=int, default=512)
p.add_argument("--ckpt_minutes", type=float, default=5)
p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--name", default=None)
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
app = AppLauncher(args).app

import json  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.distributions import Normal  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from icl.env import make_env  # noqa: E402
from icl.flow_policy import load_flow  # noqa: E402
from icl.meta_env import CueSet, MetaEnv  # noqa: E402
from icl.nets import TFEnc, mlp  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class DSRLAgent(nn.Module):
    def __init__(self, flow, cue_dim, N, td, K, hist, noise_max=2.0):
        super().__init__()
        self._flow = [flow]  # frozen, kept out of state_dict
        self.N, self.K, self.H, self.A = N, K, flow.H, flow.act_dim
        self.noise_max = noise_max
        self.enc = nn.Sequential(nn.Linear(cue_dim, 256), nn.Tanh(), nn.Linear(256, 128), nn.Tanh())
        self.hist = TFEnc(td, K) if hist else None
        cd = flow.cond_dim
        self.feat_dim = 128 + (self.hist.out + 1 if hist else 0)
        self.actor = mlp(cd + self.feat_dim, self.H * self.A, out_std=0.01)
        self.logstd = nn.Parameter(torch.zeros(1, self.H * self.A))
        self.critic = mlp(cd + N + 1 + K * td, 1, out_std=1.0)
        self.probe = mlp(self.feat_dim, N, n=2, out_std=0.01)

    @property
    def flow(self):
        return self._flow[0]

    def feat(self, cue, tok, k):
        z = [self.enc(cue)]
        if self.hist is not None:
            z += [self.hist(tok, k), (k.float() / self.K)[:, None]]
        return torch.cat(z, -1)

    def w_mean(self, obs, tfrac, cue, tok, k):
        f = self.feat(cue, tok, k)
        return self.actor(torch.cat([self.flow.cond(obs, tfrac), f], -1)), self.probe(f.detach())

    def dist(self, mean):
        return Normal(mean, self.logstd.expand_as(mean).exp())

    def value(self, obs, priv, tfrac, kfrac, tok):
        return self.critic(torch.cat([self.flow.cond(obs, tfrac), priv, kfrac[:, None], tok.flatten(1)], -1)).squeeze(-1)

    def decode(self, obs, tfrac, w):
        return self.flow.sample(obs, tfrac, w.clamp(-self.noise_max, self.noise_max).view(-1, self.H, self.A))


class ChunkRunner:
    """Per-env open-loop chunk execution; a new chunk when the previous one is used up or an attempt (re)starts."""

    def __init__(self, n, H, A, dev):
        self.H = H
        self.buf = torch.zeros(n, H, A, device=dev)
        self.cnt = torch.full((n,), H, dtype=torch.long, device=dev)

    def need(self, t):
        return (self.cnt >= self.H) | (t == 0)

    def act(self, idx, chunk):
        if len(idx):
            self.buf[idx] = chunk
            self.cnt[idx] = 0
        a = self.buf[torch.arange(len(self.cnt), device=self.cnt.device), self.cnt.clamp(max=self.H - 1)]
        self.cnt += 1
        return a


def smdp_gae(r, done, dec, v, v_boot, gamma, lam):
    """As ManiSkill dsrl_clutter.smdp_gae: GAE over decision points with per-step discounting in between."""
    T, n = r.shape
    adv = torch.zeros_like(r)
    acc_r = torch.zeros(n, device=r.device)
    acc_g = torch.ones(n, device=r.device)
    bv, ba = v_boot.clone(), torch.zeros(n, device=r.device)
    for s in reversed(range(T)):
        nt = 1.0 - done[s]
        acc_r = r[s] + gamma * nt * acc_r
        acc_g = gamma * nt * acc_g
        d = dec[s] > 0
        a_s = acc_r + acc_g * bv - v[s] + lam * acc_g * ba
        adv[s] = torch.where(d, a_s, torch.zeros_like(a_s))
        bv = torch.where(d, v[s], bv)
        ba = torch.where(d, a_s, ba)
        acc_r = torch.where(d, torch.zeros_like(acc_r), acc_r)
        acc_g = torch.where(d, torch.ones_like(acc_g), acc_g)
    return adv, adv + v


@torch.no_grad()
def evaluate(agent, E, split):
    """Deterministic (w = mean), clean cues, all n envs run K forced attempts. -> perf@k, pass@k, probe acc."""
    agent.eval()
    E.configure(split, 0.0, auto_reset=False)
    n, K, dev = E.n, E.K, E.dev
    E.begin(torch.arange(n, device=dev))
    R = ChunkRunner(n, agent.H, agent.A, dev)
    succ = torch.zeros(n, K, device=dev)
    to = torch.zeros(n, K, device=dev)
    probe = torch.zeros(n, K, device=dev)
    for _ in range(K * E.T_att + 1):
        ni = R.need(E.t).nonzero().squeeze(1)
        ch = None
        if len(ni):
            wm, pl = agent.w_mean(E.obs()[ni], E.t_frac()[ni], E.cue[ni], E.tok[ni], E.k[ni])
            ch = agent.decode(E.obs()[ni], E.t_frac()[ni], wm)
            first = E.t[ni] == 0
            kk = E.k[ni].clamp(max=K - 1)
            probe[ni[first], kk[first]] = (pl.argmax(-1) == E.target[ni]).float()[first]
        o = E.step(R.act(ni, ch))
        en = o["ended"].nonzero().squeeze(1)
        kb = o["k_before"][en].clamp(max=K - 1)
        succ[en, kb] = o["success"][en].float()
        to[en, kb] = o["timeout"][en].float()
        if not E.active.any():
            break
    within = (succ.cumsum(1) > 0).float().mean(0)
    agent.train()
    return dict(perf_at_k=succ.mean(0).tolist(), success_within=within.tolist(), timeout_rate=to.mean().item(),
                probe_acc_by_attempt=probe.mean(0).tolist())


def main():
    variant = ("hist" if args.hist else "markov") + ("-corrupt" if args.train_noise else "")
    args.name = args.name or f"dsrl-fruits-{variant}{'-mask' if args.kernel == 'mask' and args.train_noise else ''}-s{args.seed}"
    args.flow = args.flow or os.path.join(ROOT, "output", "icl", "runs", f"flow-fruits-s{args.seed}", "checkpoints", "final.pt")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    run = os.path.join(ROOT, "output", "icl", "runs", args.name)
    os.makedirs(os.path.join(run, "checkpoints"), exist_ok=True)
    commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    with open(os.path.join(run, "config.json"), "w") as f:
        json.dump(dict(vars(args), git_commit=commit), f, indent=1)
    mlog = open(os.path.join(run, "metrics.jsonl"), "a")

    dev = torch.device("cuda")
    flow = load_flow(args.flow, dev)
    T_att = torch.load(args.flow, map_location="cpu", weights_only=False).get("T_att", 200)
    cues = CueSet(torch.load(os.path.join(ROOT, "output", "icl", "data", "cues.pt"), weights_only=False), dev)
    env, _ = make_env(args.num_envs, substeps=8, seed=args.seed)
    E = MetaEnv(env, cues, K=args.K, T_att=T_att, gamma=args.gamma, shaping=args.shaping, kernel=args.kernel, seed=args.seed,
                reward=args.reward)
    print("STARTED", flush=True)
    agent = DSRLAgent(flow, cues.split["train"][0].shape[1], E.N, E.TD, args.K, args.hist, args.noise_max).to(dev)
    print(f"flow {args.flow} (H {flow.H}, steps {flow.steps}), T_att {T_att}; trainable params "
          f"{sum(q.numel() for q in agent.parameters()) / 1e6:.2f}M", flush=True)
    critic_p, probe_p = list(agent.critic.parameters()), list(agent.probe.parameters())
    skip = {id(q) for q in critic_p + probe_p}
    actor_p = [q for q in agent.parameters() if id(q) not in skip]
    opt = torch.optim.Adam([dict(params=critic_p), dict(params=actor_p), dict(params=probe_p)], lr=args.lr, eps=1e-5)

    T, n, K = args.num_steps, args.num_envs, args.K
    n_iters = args.total_timesteps // (T * n)
    it0, gstep = 0, 0
    ck_last = os.path.join(run, "checkpoints", "last.pt")
    if args.resume and os.path.exists(ck_last):
        ck = torch.load(ck_last, map_location=dev, weights_only=False)
        agent.load_state_dict(ck["agent"])
        opt.load_state_dict(ck["opt"])
        it0, gstep = ck["iter"], ck["gstep"]
        print(f"resumed from {ck_last} at iter {it0}", flush=True)

    def save(name, it):
        tmp = os.path.join(run, "checkpoints", name + ".tmp")
        torch.save(dict(agent=agent.state_dict(), opt=opt.state_dict(), iter=it, gstep=gstep, args=vars(args)), tmp)
        os.replace(tmp, os.path.join(run, "checkpoints", name))

    am = 1.0 if args.train_noise else 0.0

    def restart_training():
        E.configure("train", am, auto_reset=True)
        E.begin(torch.arange(n, device=dev))

    z = lambda *s, dt=torch.float: torch.zeros(T, n, *s, dtype=dt, device=dev)  # noqa: E731
    obs_dim = flow.obs_dim
    b_obs, b_priv, b_cue = z(obs_dim), z(E.N), z(E.cue.shape[1])
    b_tok, b_k, b_t, b_tgt = z(K, E.TD), z(dt=torch.long), z(), z(dt=torch.long)
    b_w, b_logp, b_r, b_done, b_v, b_dec = z(agent.H * agent.A), z(), z(), z(), z(), z()
    zero_stats = lambda: dict(dec=0, nst=0, phi=0.0, ends_k=torch.zeros(K, device=dev), succ_k=torch.zeros(K, device=dev),  # noqa: E731
                              to=0.0, ends=0.0)
    stats = zero_stats()
    restart_training()
    R = ChunkRunner(n, agent.H, agent.A, dev)
    t_start, t_ck = time.time(), time.time()
    for it in range(it0, n_iters):
        agent.eval()
        R.cnt.fill_(R.H)  # every env decides at the first step of a rollout
        with torch.no_grad():
            for s in range(T):
                need = R.need(E.t)
                ni = need.nonzero().squeeze(1)
                ob, tf = E.obs(), E.t_frac()
                b_obs[s], b_priv[s], b_cue[s] = ob, E.priv(), E.cue
                b_tok[s], b_k[s], b_t[s], b_tgt[s] = E.tok, E.k, tf, E.target
                b_dec[s] = need.float()
                ch = None
                if len(ni):
                    wm, _ = agent.w_mean(ob[ni], tf[ni], E.cue[ni], E.tok[ni], E.k[ni])
                    d_ = agent.dist(wm)
                    w = d_.sample()
                    b_w[s, ni], b_logp[s, ni] = w, d_.log_prob(w).sum(1)
                    b_v[s, ni] = agent.value(ob[ni], b_priv[s, ni], tf[ni], E.k_frac()[ni], E.tok[ni])
                    ch = agent.decode(ob[ni], tf[ni], w)
                o = E.step(R.act(ni, ch))
                b_r[s], b_done[s] = o["reward"], o["done"].float()
                gstep += n
                en = o["ended"]
                kb = o["k_before"].clamp(max=K - 1)
                stats["ends_k"].index_add_(0, kb[en], torch.ones_like(kb[en], dtype=torch.float))
                stats["succ_k"].index_add_(0, kb[en], o["success"][en].float())
                stats["to"] += o["timeout"].sum().item()
                stats["ends"] += en.sum().item()
                stats["phi"] += E.phi.mean().item()
                stats["nst"] += 1
                stats["dec"] += len(ni)
            v_boot = agent.value(E.obs(), E.priv(), E.t_frac(), E.k_frac(), E.tok)
            adv, ret = smdp_gae(b_r, b_done, b_dec, b_v, v_boot, args.gamma, args.gae_lambda)
        agent.train()
        sel = b_dec.flatten() > 0
        fl = lambda x: x.reshape(T * n, *x.shape[2:])[sel]  # noqa: E731
        f_obs, f_priv, f_cue, f_tok, f_k, f_t, f_tgt = (fl(x) for x in (b_obs, b_priv, b_cue, b_tok, b_k, b_t, b_tgt))
        f_w, f_lp, f_adv, f_ret = fl(b_w), fl(b_logp), fl(adv), fl(ret)
        B = len(f_w)
        mb = max(1, B // args.num_minibatches)
        adv_n = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
        warm = it < args.critic_warmup_iters
        clipfracs, probe_accs, kl_stop = [], [], False
        approx_kl = pg = v_loss = torch.zeros((), device=dev)
        for _ in range(args.update_epochs):
            perm = torch.randperm(B, device=dev)
            for i0 in range(0, B, mb):
                j = perm[i0:i0 + mb]
                loss = torch.zeros((), device=dev)
                if not warm:
                    wm, pl = agent.w_mean(f_obs[j], f_t[j], f_cue[j], f_tok[j], f_k[j])
                    d_ = agent.dist(wm)
                    logratio = d_.log_prob(f_w[j]).sum(1) - f_lp[j]
                    ratio = logratio.exp()
                    with torch.no_grad():
                        approx_kl = ((ratio - 1) - logratio).mean()
                        clipfracs.append(((ratio - 1.0).abs() > args.clip_coef).float().mean().item())
                        probe_accs.append((pl.argmax(-1) == f_tgt[j]).float().mean().item())
                    a_ = adv_n[j]
                    pg = torch.max(-a_ * ratio, -a_ * ratio.clamp(1 - args.clip_coef, 1 + args.clip_coef)).mean()
                    loss = loss + pg + F.cross_entropy(pl, f_tgt[j])
                v = agent.value(f_obs[j], f_priv[j], f_t[j], f_k[j].float() / K, f_tok[j])
                v_loss = 0.5 * ((v - f_ret[j]) ** 2).mean()
                loss = loss + args.vf_coef * v_loss
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss at iter {it}")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                for g in opt.param_groups:
                    torch.nn.utils.clip_grad_norm_(g["params"], args.max_grad_norm)
                opt.step()
                if args.target_kl and not warm and approx_kl > args.target_kl:
                    kl_stop = True
                    break
            if kl_stop:
                break
        it1 = it + 1
        if it1 % 10 == 0 or it1 == n_iters:
            el = time.time() - t_start
            m = dict(step=gstep, sps=(it1 - it0) * T * n / el, v_loss=float(v_loss), pg_loss=float(pg),
                     approx_kl=float(approx_kl), clipfrac=float(np.mean(clipfracs)) if clipfracs else 0.0,
                     probe_acc=float(np.mean(probe_accs)) if probe_accs else 0.0, logstd=agent.logstd.mean().item(),
                     decisions_per_step=stats["dec"] / max(1, stats["nst"] * n), phi_mean=stats["phi"] / max(1, stats["nst"]),
                     train_timeout_frac=stats["to"] / max(1, stats["ends"]), reward_mean=b_r.mean().item(),
                     blowups_total=E.n_blowups)
            pk = (stats["succ_k"] / stats["ends_k"].clamp(min=1)).tolist()
            m.update({f"train_perf{k + 1}": v for k, v in enumerate(pk) if stats["ends_k"][k] > 0})
            stats = zero_stats()
            if it1 % args.eval_every == 0 or it1 == n_iters:
                for sp in ("train", "test", "test_shift"):
                    r = evaluate(agent, E, sp)
                    for k in range(K):
                        m[f"eval/{sp}/perf{k + 1}"] = r["perf_at_k"][k]
                    m[f"eval/{sp}/timeout_rate"] = r["timeout_rate"]
                restart_training()
                R.cnt.fill_(R.H)
            mlog.write(json.dumps(m) + "\n")
            mlog.flush()
            evs = " ".join(f"{k[5:]}:{v:.3f}" for k, v in m.items() if k.startswith("eval/") and ("perf1" in k or f"perf{K}" in k))
            print(f"it {it1}/{n_iters} step {gstep} sps {m['sps']:.0f} perf1 {m.get('train_perf1', float('nan')):.3f} "
                  f"perfK {m.get(f'train_perf{K}', float('nan')):.3f} to {m['train_timeout_frac']:.2f} probe {m['probe_acc']:.2f} "
                  f"phi {m['phi_mean']:.3f} kl {m['approx_kl']:.3f} dec/step {m['decisions_per_step']:.2f} "
                  f"logstd {m['logstd']:.2f} blowups {E.n_blowups}" + (" | " + evs if evs else ""), flush=True)
        if time.time() - t_ck > args.ckpt_minutes * 60:
            save("last.pt", it1)
            t_ck = time.time()
    save("last.pt", n_iters)
    save("final.pt", n_iters)
    res = {sp: evaluate(agent, E, sp) for sp in ("train", "test", "test_shift")}
    with open(os.path.join(run, "results.json"), "w") as f:
        json.dump(dict(name=args.name, hist=args.hist, train_noise=args.train_noise, kernel=args.kernel, K=K, T_att=T_att,
                       seed=args.seed, steps=gstep, flow=args.flow, eval_n=n, results=res), f, indent=1)
    for sp, r in res.items():
        print(f"[final] {sp}: perf@k {[round(x, 3) for x in r['perf_at_k']]} pass@k "
              f"{[round(x, 3) for x in r['success_within']]} to {r['timeout_rate']:.2f}", flush=True)
    print(f"done in {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)
