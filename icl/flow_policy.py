"""Flow-matching action-chunk policy for DSRL. Copied from ManiSkill examples/baselines/icl/flow_policy.py (same model,
loss and sampler) so the RoboLab experiment matches the PickClutter DSRL setup. Original docstring follows.


pi(a_{t:t+H} | obs, t/T_att): rectified-flow velocity net v(x_s, s, cond), x a (H, A) chunk; x_s = (1 - s) x0 + s x1,
x0 ~ N(0, I), x1 = demo chunk, target x1 - x0. Sampling is deterministic Euler from the initial noise w over `steps`
steps, so a noise policy pi(w | ...) fully determines the action chunk (DSRL).
LoLip penalty (user spec): one Euler step x + v/N with N=500 must not shrink a random direction by more than
s_min = T^(-1/N) (T=50): penalises the flow for being too contractive anywhere, which keeps the noise -> action map
steerable (different w stay distinguishable after the full integration).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.functional import jvp


def lolip_penalty(v, x_t, s, cond, N=500, T=50.0):
    """As specified by the user (v: velocity net, signature v(x, s, cond)). Returns (penalty, fraction violating)."""
    s_min = T ** (-1 / N)                              # floor: 0.99221
    u = torch.randn_like(x_t)                          # random direction
    u = u / u.flatten(1).norm(dim=1).view(-1, 1, 1)    # unit length
    step = lambda x: x + v(x, s, cond) / N             # one Euler step  # noqa: E731
    _, Ju = jvp(step, x_t, u, create_graph=True)       # Jacobian times u
    r = Ju.flatten(1).norm(dim=1)                      # stretch along u
    return 0.5 * F.relu(s_min - r).mean(), (r < s_min).float().mean().detach()


def sin_emb(s, dim=32):
    half = dim // 2
    f = torch.exp(-math.log(1000.0) * torch.arange(half, device=s.device) / half)
    a = s[:, None] * f[None] * 1000.0
    return torch.cat([a.sin(), a.cos()], -1)


class ResBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.ln, self.l1, self.l2 = nn.LayerNorm(d), nn.Linear(d, d), nn.Linear(d, d)

    def forward(self, x):
        return x + self.l2(F.silu(self.l1(self.ln(x))))


class FlowPolicy(nn.Module):
    """Velocity net on [x (H*A), sin_emb(s), normalised obs, t/T_att]. obs normalisation stats are buffers (from data)."""

    def __init__(self, obs_dim, act_dim, H=4, hidden=512, blocks=4, steps=10):
        super().__init__()
        self.obs_dim, self.act_dim, self.H, self.steps = obs_dim, act_dim, H, steps
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))
        self.cond_dim = obs_dim + 1
        self.inp = nn.Linear(H * act_dim + 32 + self.cond_dim, hidden)
        self.blocks = nn.Sequential(*[ResBlock(hidden) for _ in range(blocks)])
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, H * act_dim))

    def cond(self, obs, tfrac):
        return torch.cat([((obs - self.obs_mean) / self.obs_std).clamp(-10, 10), tfrac[:, None]], -1)

    def v(self, x, s, cond):
        """x (B, H, A), s (B,), cond (B, cond_dim) -> velocity (B, H, A)."""
        h = self.inp(torch.cat([x.flatten(1), sin_emb(s), cond], -1))
        return self.out(self.blocks(h)).view_as(x)

    def sample(self, obs, tfrac, w=None, steps=None):
        """Deterministic Euler from initial noise w (B, H, A) (default N(0, I)) -> action chunk in [-1, 1]."""
        steps = steps or self.steps
        c = self.cond(obs, tfrac)
        x = torch.randn(len(obs), self.H, self.act_dim, device=obs.device) if w is None else w
        for i in range(steps):
            s = torch.full((len(obs),), i / steps, device=obs.device)
            x = x + self.v(x, s, c) / steps
        return x.clamp(-1, 1)

    def cfm_loss(self, obs, tfrac, x1, lolip_w=0.0, lolip_N=500, lolip_T=50.0):
        c = self.cond(obs, tfrac)
        x0 = torch.randn_like(x1)
        s = torch.rand(len(x1), device=x1.device)
        xs = (1 - s)[:, None, None] * x0 + s[:, None, None] * x1
        cfm = ((self.v(xs, s, c) - (x1 - x0)) ** 2).mean()
        if lolip_w > 0:
            pen, frac = lolip_penalty(self.v, xs, s, c, N=lolip_N, T=lolip_T)
        else:
            pen = frac = torch.zeros((), device=x1.device)
        return cfm, pen, frac


def load_flow(path, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    f = FlowPolicy(**ck["kw"]).to(dev)
    f.load_state_dict(ck["ema"] if "ema" in ck else ck["model"])
    f.eval().requires_grad_(False)
    return f
