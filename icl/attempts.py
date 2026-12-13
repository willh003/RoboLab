"""Attempt-level wrapper around the fruits-bin env, shared by demo collection, flow eval and DSRL.

An attempt ends when any fruit is placed in the bin (hit = its index; success iff hit == target) or after T_att
control steps (hit = -1). Episodes start from a fresh random layout with the robot at home; restart_attempt()
restores the episode's start state exactly (icl/restore.py), for K-attempt meta-episodes.
"""
import torch

from icl.env import FRUITS, apply_layout, object_poses, sample_layout
from icl.restore import get_state, restore
from icl.scripted import Geometry, policy_obs, to_env_action


class FruitsAttempts:
    def __init__(self, env, T_att=200, seed=0, settle_steps=40):
        self.env, self.T_att = env, T_att
        self.n, self.dev = env.num_envs, env.device
        self.gen = torch.Generator().manual_seed(seed)
        ids = torch.arange(self.n, device=self.dev)
        env.reset()
        xy, yaw = sample_layout(self.n, self.gen)
        apply_layout(env, ids, xy, yaw)
        zero = torch.zeros(self.n, 7, device=self.dev)
        for _ in range(settle_steps):
            env.step(zero)
        # rest height of each fruit's root when upright (drop from the authored height and measure)
        self.rest_z = object_poses(env)[..., 2].median(0).values + 0.002
        self.home = get_state(env)       # robot at home (fruits wherever they settled)
        self.start = get_state(env)      # per-env episode start states (filled by new_episode)
        self.geo = Geometry(env)
        self.t = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        self.new_episode(ids)

    def new_episode(self, ids, xy=None, yaw=None):
        """Robot to home, fruits to a new random layout (or the given one), at rest; saves the start state."""
        if xy is None:
            xy, yaw = sample_layout(len(ids), self.gen)
        restore(self.env, self.home, ids)
        apply_layout(self.env, ids, xy, yaw, self.rest_z)
        self.env.sim.forward()
        self.env.scene.update(dt=0.0)
        cur = get_state(self.env)
        for k, v in cur.items():
            for a, d in v.items():
                for f, t in d.items():
                    self.start[k][a][f][ids] = t[ids]
        self.t[ids] = 0

    def restart_attempt(self, ids):
        restore(self.env, self.start, ids)
        self.t[ids] = 0

    def obs(self):
        return policy_obs(self.env, self.geo)

    def t_frac(self):
        return self.t.float() / self.T_att

    def step(self, a_norm):
        """a_norm (n, 7) normalised actions. Returns dict(hit (n,), ended (n,)); caller resets ended envs."""
        self.env.step(to_env_action(a_norm))
        self.t += 1
        placed = self.geo.in_bin(self.geo.centres(self.env))  # (n, k)
        any_p = placed.any(1)
        hit = torch.where(any_p, placed.float().argmax(1), torch.full_like(self.t, -1))
        ended = any_p | (self.t >= self.T_att)
        return dict(hit=hit, ended=ended)


N_OBJ = len(FRUITS)
