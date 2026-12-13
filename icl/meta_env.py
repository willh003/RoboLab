"""K-attempt meta-episodes with a language cue on the fruits-bin scene (mirrors ManiSkill attempt_env.MultiAttemptEnv,
forced-K mode).

Episode: a command (frozen MiniLM embedding, icl/cue_bank.py) names the hidden target fruit. K attempts of at most
T_att control steps. An attempt ends when any fruit lands in the bin (hit) or at timeout. Every attempt end restores
the episode's start state exactly (same layout, robot at home) and writes a feedback token
  [placed-fruit one-hot (6) | timeout (1) | success (1)]
into slot k; the episode always runs all K attempts (forced K), so perf@k is defined.
Training cue corruption (per meta-episode alpha ~ U(0, alpha_max), shared by all K attempts):
  kernel 'noise': e' = (1 - alpha) e + alpha * eps, eps ~ N(0, I / d)   (d = 384, same scale as a unit embedding)
  kernel 'mask' : each word of the command replaced by [MASK] w.p. alpha (precomputed in cue_bank, alpha on a 0.1 grid)
Test cues are clean (alpha = 0): the test-time task is an MDP; the shift is in the expression type.
Reward ('diff', default): r = (1[success] + shaping * (gamma * Phi(s') - Phi(s))) / (1 - gamma), Phi(terminal) = 0
  (potential-based shaping; s' is the post-restart state, so a timeout drops Phi and hovering is not rewarded).
Reward ('level', ManiSkill dsrl_clutter; first run): r = shaping * Phi(s') while the episode continues
  + (1[success] + shaping * Phi_end * 1[ends without success]) / (1 - gamma). Hacked: holding the target over
  the bin until timeout earns ~ as much as success (timeouts -> 0.96, eval success -> 0 by 10M steps).
Phi in [0, 1] = (reach + lift + lift * over-bin) / 3 towards the TRUE target.
"""
import torch
import torch.nn.functional as F

from icl.attempts import N_OBJ, FruitsAttempts
from icl.scripted import flange


class CueSet:
    def __init__(self, bank, dev):
        self.split = {s: (bank[s]["emb"].to(dev), bank[s]["y"].to(dev)) for s in ("train", "test", "test_shift")}
        self.mask_emb = bank["masked"]["emb"].to(dev)  # (A, D, n_train, d)

    def sample(self, split, m, alpha, kernel, gen=None):
        """m cues from a split; alpha (m,) corruption levels (train only). -> (emb (m, d), target (m,))."""
        emb, y = self.split[split]
        i = torch.randint(0, len(y), (m,), device=emb.device, generator=gen)
        e = emb[i].clone()
        if kernel == "noise":
            eps = torch.randn_like(e) / e.shape[1] ** 0.5
            e = (1 - alpha[:, None]) * e + alpha[:, None] * eps
        elif kernel == "mask":
            assert split == "train"
            ai = (alpha * 10).round().long().clamp(0, self.mask_emb.shape[0] - 1)
            di = torch.randint(0, self.mask_emb.shape[1], (m,), device=e.device)
            e = self.mask_emb[ai, di, i]
        return e, y[i]


class MetaEnv:
    def __init__(self, env, cues: CueSet, K=4, T_att=200, gamma=0.98, shaping=1.0, kernel="noise", seed=0,
                 reward="diff"):
        self.A = FruitsAttempts(env, T_att=T_att, seed=seed)
        self.reward_mode = reward
        self.cues, self.K, self.T_att, self.gamma, self.shaping, self.kernel = cues, K, T_att, gamma, shaping, kernel
        self.n, self.dev, self.N = self.A.n, self.A.dev, N_OBJ
        self.TD = self.N + 2
        n, dev = self.n, self.dev
        self.cue = torch.zeros(n, cues.split["train"][0].shape[1], device=dev)
        self.target = torch.zeros(n, dtype=torch.long, device=dev)
        self.k = torch.zeros(n, dtype=torch.long, device=dev)
        self.tok = torch.zeros(n, K, self.TD, device=dev)
        self.alpha = torch.zeros(n, device=dev)
        self.active = torch.ones(n, dtype=torch.bool, device=dev)
        self.auto_reset = True
        self.n_blowups = 0
        self.split, self.alpha_max = "train", 0.0
        self.c0 = torch.zeros(n, 3, device=dev)  # target centroid at episode start (for the lift term)
        self.begin(torch.arange(n, device=dev))

    # ------------------------------------------------------------------ episodes
    def configure(self, split, alpha_max, auto_reset=True):
        self.split, self.alpha_max, self.auto_reset = split, alpha_max, auto_reset

    def begin(self, idx):
        m = len(idx)
        alpha = torch.rand(m, device=self.dev) * self.alpha_max
        kern = self.kernel if (self.alpha_max > 0 and self.split == "train") else "none"
        e, y = self.cues.sample(self.split, m, alpha, kern)
        self.cue[idx], self.target[idx], self.alpha[idx] = e, y, alpha
        self.k[idx] = 0
        self.tok[idx] = 0
        self.active[idx] = True
        self.A.new_episode(idx)
        self.c0[idx] = self.A.geo.centres(self.A.env)[idx, self.target[idx]]
        self.phi = self.potential()

    # ------------------------------------------------------------------ observations
    @property
    def t(self):
        return self.A.t

    def obs(self):
        return self.A.obs()

    def t_frac(self):
        return self.A.t_frac()

    def k_frac(self):
        return self.k.float() / self.K

    def priv(self):
        return F.one_hot(self.target, self.N).float()

    def potential(self):
        geo, env = self.A.geo, self.A.env
        c = geo.centres(env)[torch.arange(self.n, device=self.dev), self.target]
        fp, _ = flange(env)
        tip = fp - torch.tensor([0.0, 0.0, 0.15], device=self.dev)
        reach = 1 - torch.tanh(5 * (tip - c).norm(dim=1))
        lift = ((c[:, 2] - self.c0[:, 2]) / 0.1).clamp(0, 1)
        over = 1 - torch.tanh(5 * (c[:, :2] - geo.bin_xy).norm(dim=1))
        return (reach + lift + lift * over) / 3

    # ------------------------------------------------------------------ step
    def blown_up(self):
        """Envs whose physics diverged (non-finite state, or a fruit / the flange flung > 3 m): rare at 512 envs."""
        ob = self.A.obs()
        c = self.A.geo.centres(self.A.env)
        return ~torch.isfinite(ob).all(1) | (c.abs() > 3).flatten(1).any(1) | (ob.abs() > 100).any(1)

    def step(self, a_norm):
        phi_prev = self.phi.clone()
        o = self.A.step(a_norm)
        bad = self.blown_up()
        if bad.any():  # end the episode with zero reward and start a fresh one (or deactivate during eval)
            bi = bad.nonzero().squeeze(1)
            self.n_blowups += len(bi)
            if self.auto_reset:
                self.begin(bi)
            else:
                self.A.new_episode(bi)
                self.active[bi] = False
            o["ended"] = o["ended"] & ~bad
        hit, ended = o["hit"], o["ended"] & self.active
        success = ended & (hit == self.target)
        timeout = ended & (hit < 0)
        tok = torch.zeros(self.n, self.TD, device=self.dev)
        tok[:, : self.N] = F.one_hot(hit.clamp(min=0), self.N).float() * (hit >= 0)[:, None].float()
        tok[:, self.N] = timeout.float()
        tok[:, self.N + 1] = success.float()
        ei = ended.nonzero().squeeze(1)
        slot = self.k.clamp(max=self.K - 1)
        self.tok[ei, slot[ei]] = tok[ei]
        k_before = self.k.clone()
        self.k = self.k + ended.long()
        done = ended & (self.k >= self.K)
        phi_end = self.potential()
        ri = (ended & ~done).nonzero().squeeze(1)
        if len(ri):
            self.A.restart_attempt(ri)
        di = done.nonzero().squeeze(1)
        if len(di):
            if self.auto_reset:
                self.begin(di)
            else:
                self.active[di] = False
        self.phi = self.potential()
        if self.reward_mode == "diff":  # potential-based (policy-invariant); Phi = 0 at episode end
            phi_next = self.phi * (~done).float()
            reward = (success.float() + self.shaping * (self.gamma * phi_next - phi_prev)) / (1 - self.gamma)
        else:  # "level" (first run): hackable -- hovering the target over the bin until timeout ~ success
            fail_end = done & ~success
            reward = self.shaping * self.phi * (~done).float() \
                + (success.float() + self.shaping * phi_end * fail_end.float()) / (1 - self.gamma)
        reward = reward * (self.active | done).float() * (~bad).float()
        return dict(reward=reward, success=success, ended=ended, done=done | bad, hit=hit,
                    timeout=timeout, k_before=k_before, blowup=bad)
