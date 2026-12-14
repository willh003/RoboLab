"""GT-state geometry, policy I/O and the scripted oracle for the fruits-bin scene (library; needs a running app).

Action space seen by policies (flow, oracle labels) is normalised to [-1, 1]^7:
  env action = [a[:3] * POS_LIM, a[3:6] * ROT_LIM, a[6] > 0]   (DroidRelIK; env units are scaled by 0.5 inside the term)
so |a| = 1 commands 5 cm / 0.1 rad per 15 Hz step (the arm only tracks ~25-30% of that per step).
"""
import torch
from isaaclab.utils.math import axis_angle_from_quat, quat_apply, quat_apply_inverse, quat_inv, quat_mul

from icl.env import CONTAINER, FRUITS, object_poses

IK_SCALE = 0.5   # DroidRelIKActionCfg.arm_action.scale
POS_LIM = 0.1    # env action units -> 5 cm per step
ROT_LIM = 0.2    # env action units -> 0.1 rad per step
HOVER_Z = 0.40   # flange height for transport; carried fruit hangs ~0.15-0.2 m below and must clear the bin rim (0.155)
OBS_DIM = 7 + 1 + 3 + 4 + len(FRUITS) * 7


def to_env_action(a):
    """Normalised policy action (B, 7) in [-1, 1] -> DroidRelIK env action."""
    return torch.cat([a[:, :3] * POS_LIM, a[:, 3:6] * ROT_LIM, (a[:, 6:7] > 0).float()], 1)


def world_aabb(env, name):
    """Env-local axis-aligned bounds of an asset's env_0 prim, from USD (authored pose: USD is not synced under fabric)."""
    import omni.usd
    from pxr import Usd, UsdGeom

    stage = omni.usd.get_context().get_stage()
    path = f"/World/envs/env_0/scene/{name}"  # (kinematic bodies are not RigidObjects, so not via env.scene[name])
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    r = cache.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange()
    o = env.scene.env_origins[0].cpu()
    return torch.tensor(list(r.GetMin())) - o, torch.tensor(list(r.GetMax())) - o


class Geometry:
    """Static scene geometry: fruit centroid offsets (roots sit at mesh bases) and the bin AABB."""

    def __init__(self, env):
        dev = env.device
        offs = []
        for f in FRUITS:
            lo_, hi_ = world_aabb(env, f)
            c = ((lo_ + hi_) / 2).to(dev)
            d = env.scene[f].data.default_root_state[0]
            offs.append(quat_apply_inverse(d[None, 3:7], (c - d[:3])[None])[0])
        self.offs = torch.stack(offs)  # (n_obj, 3), object frame
        lo, hi = world_aabb(env, CONTAINER)
        self.bin_lo, self.bin_hi = lo.to(dev), hi.to(dev)
        self.bin_xy = ((self.bin_lo[:2] + self.bin_hi[:2]) / 2)[None]

    def centres(self, env):
        """(N, n_obj, 3) env-local fruit centroids."""
        p = object_poses(env)
        n, k = p.shape[:2]
        q = torch.stack([env.scene[f].data.root_quat_w for f in FRUITS], 1)
        return p[..., :3] + quat_apply(q.reshape(-1, 4), self.offs[None].expand(n, k, 3).reshape(-1, 3)).reshape(n, k, 3)

    def in_bin(self, c, margin=0.01):
        """c (..., 3) centroids -> fruit inside the bin footprint and below rim + 2 cm (i.e. released, not carried)."""
        lo, hi = self.bin_lo, self.bin_hi
        return ((c[..., :2] > lo[:2] + margin) & (c[..., :2] < hi[:2] - margin)).all(-1) & (c[..., 2] < hi[2] + 0.02)


def flange(env):
    r = env.scene["robot"]
    i = r.data.body_names.index("base_link")
    return r.data.body_pos_w[:, i] - env.scene.env_origins, r.data.body_quat_w[:, i]


def policy_obs(env, geo):
    """Cue-blind GT observation (N, OBS_DIM): arm joints, gripper [0,1], flange pos + quat, fruit centroids + quats
    (FRUITS order; the target is NOT included)."""
    r = env.scene["robot"]
    names = r.data.joint_names
    arm = r.data.joint_pos[:, [names.index(f"panda_joint{i}") for i in range(1, 8)]]
    grip = r.data.joint_pos[:, names.index("finger_joint")][:, None] / (torch.pi / 4)
    fp, fq = flange(env)
    c = geo.centres(env)
    q = torch.stack([env.scene[f].data.root_quat_w for f in FRUITS], 1)
    q = q * torch.where(q[..., :1] < 0, -1.0, 1.0)  # canonical sign
    return torch.cat([arm, grip, fp, fq, c.flatten(1), q.flatten(1)], 1)


class Oracle:
    """Vectorised GT phase machine; outputs normalised actions.

    Phases: 0 above fruit, 1 descend, 2 close, 3 lift, 4 over bin, 5 open, 6 done (hold).
    """

    def __init__(self, env, geo, grasp_dz=0.13, min_flange_z=0.17, close_steps=15):
        self.env, self.geo = env, geo
        self.grasp_dz, self.min_flange_z, self.close_steps = grasp_dz, min_flange_z, close_steps
        n, dev = env.num_envs, env.device
        self.target = torch.zeros(n, dtype=torch.long, device=dev)
        self.phase = torch.zeros(n, dtype=torch.long, device=dev)
        self.timer = torch.zeros(n, dtype=torch.long, device=dev)
        self.q0 = flange(env)[1].clone()  # home orientation (call after reset)

    def reset(self, ids, target):
        self.target[ids] = target
        self.phase[ids] = 0
        self.timer[ids] = 0

    def act(self):
        env, n = self.env, self.env.num_envs
        ar = torch.arange(n, device=env.device)
        pos, quat = flange(env)
        obj = self.geo.centres(env)[ar, self.target]
        p, t = self.phase, self.timer

        grasp = obj.clone()
        grasp[:, 2] = (grasp[:, 2] + self.grasp_dz).clamp(min=self.min_flange_z)
        pre = grasp.clone()
        pre[:, 2] += 0.12
        lift = pos.clone()
        lift[:, 2] = HOVER_Z
        over_bin = torch.cat([self.geo.bin_xy.expand(n, 2), torch.full((n, 1), HOVER_Z, device=env.device)], 1)
        goal = pos.clone()
        for ph, g in ((0, pre), (1, grasp), (3, lift), (4, over_bin)):
            goal = torch.where((p == ph)[:, None], g, goal)
        err = goal - pos
        dist = err.norm(dim=1)

        nxt = p.clone()
        nxt = torch.where((p == 0) & ((dist < 0.01) | (t > 60)), 1, nxt)
        nxt = torch.where((p == 1) & ((dist < 0.006) | (t > 30)), 2, nxt)
        nxt = torch.where((p == 2) & (t > self.close_steps), 3, nxt)
        nxt = torch.where((p == 3) & ((dist < 0.02) | (t > 30)), 4, nxt)
        nxt = torch.where((p == 4) & ((dist < 0.015) | (t > 100)), 5, nxt)
        nxt = torch.where((p == 5) & (t > 15), 6, nxt)
        self.timer = torch.where(nxt != p, 0, t + 1)
        self.phase = nxt

        dpos = err.clamp(-0.05, 0.05)
        drot = axis_angle_from_quat(quat_mul(self.q0, quat_inv(quat))).clamp(-0.1, 0.1)
        hold = (p == 2) | (p >= 5)
        dpos = torch.where(hold[:, None], torch.zeros_like(dpos), dpos)
        grip = torch.where((p >= 2) & (p <= 4), 1.0, -1.0)[:, None]
        return torch.cat([dpos / IK_SCALE / POS_LIM, drot / IK_SCALE / ROT_LIM, grip], 1).clamp(-1, 1)
