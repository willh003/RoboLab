"""DSRL noise-policy agent (shared by icl/dsrl.py and icl/bc_init.py; no Isaac imports)."""
import torch
import torch.nn as nn
from torch.distributions import Normal

from icl.nets import TFEnc, mlp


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
