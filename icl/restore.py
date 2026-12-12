"""Exact state save/restore for multi-attempt episodes.

The relative-IK action term and binary gripper term are stateless across steps (the IK target is
recomputed from the current flange pose), so scene state = articulation + rigid-object state.
"""
import torch


def get_state(env):
    """Env-local scene state, cloned so later sim steps do not alias it."""
    st = env.scene.get_state(is_relative=True)
    return {k: {a: {f: t.clone() for f, t in d.items()} for a, d in v.items()} for k, v in st.items()}


def restore(env, state, env_ids: torch.Tensor):
    """Write the saved state of env_ids back into the sim, leaving other envs untouched."""
    sub = {k: {a: {f: t[env_ids] for f, t in d.items()} for a, d in v.items()} for k, v in state.items()}
    env.scene.reset_to(sub, env_ids, is_relative=True)
    env.sim.forward()
    env.scene.update(dt=0.0)
