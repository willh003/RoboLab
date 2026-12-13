"""Small networks for the DSRL noise policy (copied from ManiSkill examples/baselines/icl/models.py: layer_init, mlp,
TFEnc over attempt-feedback tokens)."""
import numpy as np
import torch
import torch.nn as nn


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


def mlp(i, o, h=256, n=3, act=nn.Tanh, out_std=np.sqrt(2)):
    layers, d = [], i
    for _ in range(n):
        layers += [layer_init(nn.Linear(d, h)), act()]
        d = h
    layers.append(layer_init(nn.Linear(d, o), std=out_std))
    return nn.Sequential(*layers)


class TFEnc(nn.Module):
    out = 64

    def __init__(self, td, K, d=64):
        super().__init__()
        self.proj, self.cls = nn.Linear(td, d), nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.randn(1, K + 1, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)

    def forward(self, tok, k):
        n, K, _ = tok.shape
        x = torch.cat([self.cls.expand(n, 1, -1), self.proj(tok)], 1) + self.pos[:, : K + 1]
        pad = torch.arange(K + 1, device=tok.device)[None] > k[:, None]
        return self.tf(x, src_key_padding_mask=pad)[:, 0]


