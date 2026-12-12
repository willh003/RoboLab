"""Scripted GT-state oracle for the fruits-bin scene, plus an exact-restore check.

Each env gets a target fruit (env i -> FRUITS[i % 6]). The oracle reads GT poses and drives the DROID
relative-IK action: above fruit -> descend -> close -> lift -> over bin -> open.

Restore check: save the scene state after layout settle, run the oracle, restore, run it again, and
compare final object poses. If restore is exact (and physics deterministic) the two runs match.

python -u icl/oracle.py --headless --num_envs 64 --substeps 4
python -u icl/oracle.py --headless --enable_cameras --cameras --num_envs 4 --out <dir>   # screenshots
"""
import argparse
import os
import resource
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--substeps", type=int, default=4)
parser.add_argument("--steps", type=int, default=300)
parser.add_argument("--grasp_dz", type=float, default=0.13, help="flange height above fruit centre at grasp")
parser.add_argument("--min_flange_z", type=float, default=0.17, help="floor on flange height (fingertips ~0.163 below)")
parser.add_argument("--close_steps", type=int, default=15)
parser.add_argument("--cameras", action="store_true")
parser.add_argument("--out", type=str, default="")
parser.add_argument("--seed", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import sys  # noqa: E402

import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from icl.env import FRUITS, CONTAINER, make_env, object_poses, randomize_layout  # noqa: E402
from icl.restore import get_state, restore  # noqa: E402

from isaaclab.utils.math import axis_angle_from_quat, quat_apply, quat_apply_inverse, quat_inv, quat_mul  # noqa: E402

ACTION_SCALE = 0.5  # DroidRelIKActionCfg.arm_action.scale
HOVER_Z = 0.40      # flange height for transport; carried fruit hangs ~0.15-0.2 below, must clear bin rim (0.155)


def world_aabb(env, name):
    """Env-local axis-aligned bounds of an asset's env_0 prim, from USD."""
    import omni.usd
    from pxr import Usd, UsdGeom

    stage = omni.usd.get_context().get_stage()
    path = env.scene[name].cfg.prim_path.replace("{ENV_REGEX_NS}", "/World/envs/env_0").replace("env_.*", "env_0")
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    r = cache.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange()
    o = env.scene.env_origins[0].cpu()
    lo = torch.tensor(list(r.GetMin())) - o
    hi = torch.tensor(list(r.GetMax())) - o
    return lo, hi


def centroid_offsets(env):
    """Per-fruit offset of the mesh bbox centre from the root, in the object frame (roots sit at mesh bases).

    With fabric on, USD keeps the authored poses, so compare the USD bbox against the authored default root state.
    """
    offs = []
    for f in FRUITS:
        lo_, hi_ = world_aabb(env, f)
        c = ((lo_ + hi_) / 2).to(env.device)
        d = env.scene[f].data.default_root_state[0]
        offs.append(quat_apply_inverse(d[None, 3:7], (c - d[:3])[None])[0])
    return torch.stack(offs)  # (n_obj, 3)


def object_centres(env, offs):
    p = object_poses(env)
    n, k = p.shape[:2]
    q = torch.stack([env.scene[f].data.root_quat_w for f in FRUITS], 1)
    return p[..., :3] + quat_apply(q.reshape(-1, 4), offs[None].expand(n, k, 3).reshape(-1, 3)).reshape(n, k, 3)


class Oracle:
    """Vectorized phase machine. Phases: 0 pregrasp, 1 descend, 2 close, 3 lift, 4 transport, 5 release, 6 done."""

    def __init__(self, env, target_idx, bin_xy, offs):
        self.env, self.target, self.bin_xy, self.offs = env, target_idx, bin_xy, offs
        self.robot = env.scene["robot"]
        self.ee = self.robot.data.body_names.index("base_link")
        n = env.num_envs
        self.phase = torch.zeros(n, dtype=torch.long, device=env.device)
        self.timer = torch.zeros(n, dtype=torch.long, device=env.device)
        self.q0 = self.robot.data.body_quat_w[:, self.ee].clone()
        self.lifted = torch.zeros(n, dtype=torch.bool, device=env.device)
        self.z0 = None

    def reset(self):
        self.phase.zero_(); self.timer.zero_(); self.lifted.zero_()
        self.q0 = self.robot.data.body_quat_w[:, self.ee].clone()
        self.z0 = object_centres(self.env, self.offs)[torch.arange(self.env.num_envs), self.target, 2].clone()
        n, dev = self.env.num_envs, self.env.device
        self.d_close = torch.zeros(n, 3, device=dev)
        self.t_desc = torch.zeros(n, dtype=torch.long, device=dev)
        self.grip_closed = torch.zeros(n, device=dev)
        self.dropped = torch.zeros(n, dtype=torch.bool, device=dev)
        self.release_xy = torch.zeros(n, 2, device=dev)

    def act(self):
        env, n = self.env, self.env.num_envs
        ar = torch.arange(n, device=env.device)
        pos = self.robot.data.body_pos_w[:, self.ee] - env.scene.env_origins
        quat = self.robot.data.body_quat_w[:, self.ee]
        obj = object_centres(env, self.offs)[ar, self.target]
        p, t = self.phase, self.timer

        goal = pos.clone()
        grasp = obj.clone(); grasp[:, 2] = (grasp[:, 2] + args.grasp_dz).clamp(min=args.min_flange_z)
        pre = grasp.clone(); pre[:, 2] += 0.12
        lift = pos.clone(); lift[:, 2] = HOVER_Z
        over_bin = torch.cat([self.bin_xy.expand(n, 2), torch.full((n, 1), HOVER_Z, device=env.device)], 1)
        for ph, g in ((0, pre), (1, grasp), (3, lift), (4, over_bin)):
            goal = torch.where((p == ph)[:, None], g, goal)
        err = goal - pos
        dist = err.norm(dim=1)

        # phase transitions
        nxt = p.clone()
        nxt = torch.where((p == 0) & ((dist < 0.01) | (t > 60)), 1, nxt)
        nxt = torch.where((p == 1) & ((dist < 0.006) | (t > 30)), 2, nxt)
        nxt = torch.where((p == 2) & (t > args.close_steps), 3, nxt)
        nxt = torch.where((p == 3) & ((dist < 0.02) | (t > 30)), 4, nxt)
        self.lifted |= (p == 3) & (obj[:, 2] > self.z0 + 0.08)
        # dropped in transport: was lifted, still carrying, but object far below the gripper
        self.dropped |= self.lifted & (p == 4) & ((pos[:, 2] - obj[:, 2]) > 0.25)
        self.release_xy = torch.where(((p == 5) & (t == 0))[:, None], obj[:, :2], self.release_xy)
        if os.environ.get("ICL_TRACE"):
            e = int(os.environ["ICL_TRACE"])
            jp = self.robot.data.joint_pos[e, :7]
            print(f"TRACE p{int(p[e])} t{int(t[e])} flange {[round(v, 3) for v in pos[e].tolist()]} goal {[round(v, 3) for v in goal[e].tolist()]} "
                  f"obj {[round(v, 3) for v in obj[e].tolist()]} q {[round(v, 2) for v in jp.tolist()]}")
        nxt = torch.where((p == 4) & ((dist < 0.015) | (t > 100)), 5, nxt)
        nxt = torch.where((p == 5) & (t > 15), 6, nxt)
        # diagnostics at phase transitions
        fj = self.robot.data.joint_pos[:, self.robot.data.joint_names.index("finger_joint")] / (torch.pi / 4)
        at_close = (p == 1) & (nxt == 2)
        self.d_close = torch.where(at_close[:, None], pos - obj, self.d_close)
        self.t_desc = torch.where(at_close, t, self.t_desc)
        self.grip_closed = torch.where((p == 2) & (nxt == 3), fj, self.grip_closed)
        self.timer = torch.where(nxt != p, 0, t + 1)
        self.phase = nxt

        dpos = err.clamp(-0.05, 0.05)  # arm tracks only ~25-30% of a commanded delta per step
        drot = axis_angle_from_quat(quat_mul(self.q0, quat_inv(quat))).clamp(-0.1, 0.1)
        grip = ((p >= 2) & (p <= 4)).float()[:, None]
        hold = (p == 2) | (p >= 5)
        dpos = torch.where(hold[:, None], torch.zeros_like(dpos), dpos)
        return torch.cat([dpos / ACTION_SCALE, drot / ACTION_SCALE, grip], dim=1)


def in_bin(poses, lo, hi, margin=0.01):
    xy, z = poses[..., :2], poses[..., 2]
    return ((xy > lo[:2] + margin) & (xy < hi[:2] - margin)).all(-1) & (z < hi[2] + 0.02)


def run(env, oracle, steps, snap=None):
    oracle.reset()
    for s in range(steps):
        env.step(oracle.act())
        if snap is not None and s in snap:
            snap[s] = {k: v.clone() for k, v in env.obs_buf["image_obs"].items()}
    return object_poses(env)


env, _ = make_env(args.num_envs, cameras=args.cameras, substeps=args.substeps, seed=args.seed)
dev = env.device
n = args.num_envs
env.reset()
ids = torch.arange(n, device=dev)
randomize_layout(env, ids, torch.Generator().manual_seed(args.seed))
zero = torch.zeros(n, 7, device=dev)
for _ in range(30):
    env.step(zero)

lo, hi = world_aabb(env, CONTAINER)
lo, hi = lo.to(dev), hi.to(dev)
print("bin aabb lo", lo.tolist(), "hi", hi.tolist())
for f in FRUITS:
    a, b = world_aabb(env, f)
    print(f"  {f:10s} size {[round(v, 3) for v in (b - a).tolist()]}")
robot = env.scene["robot"]
ee = robot.data.body_names.index("base_link")
print("robot root", (robot.data.root_pos_w[0] - env.scene.env_origins[0]).tolist(), robot.data.root_quat_w[0].tolist())
print("flange pos", (robot.data.body_pos_w[0, ee] - env.scene.env_origins[0]).tolist(), "quat", robot.data.body_quat_w[0, ee].tolist())

target = ids % len(FRUITS)
bin_xy = ((lo[:2] + hi[:2]) / 2)[None]
offs = centroid_offsets(env)
print("centroid offsets (obj frame):", {f: [round(v, 3) for v in offs[i].tolist()] for i, f in enumerate(FRUITS)})
oracle = Oracle(env, target, bin_xy, offs)
state0 = get_state(env)
start = object_poses(env)

snap = {0: None, 60: None, 110: None, args.steps - 1: None} if args.cameras else None
t0 = time.time()
end1 = run(env, oracle, args.steps, snap)
el = time.time() - t0
ar = torch.arange(n, device=dev)
succ1 = in_bin(end1[ar, target], lo, hi)
others = torch.ones(n, len(FRUITS), dtype=torch.bool, device=dev); others[ar, target] = False
moved = ((end1[..., :2] - start[..., :2]).norm(dim=-1) > 0.03) & others
print(f"run1: {args.steps} steps in {el:.1f}s; success {succ1.float().mean():.3f}, lifted {oracle.lifted.float().mean():.3f}, "
      f"envs with another fruit moved >3cm {moved.any(1).float().mean():.3f}, other fruit in bin {in_bin(end1, lo, hi)[others.reshape(n, -1)].reshape(n, -1).any(1).float().mean():.3f}")
for i, f in enumerate(FRUITS):
    m = target == i
    print(f"  {f:10s} success {succ1[m].float().mean():.2f} lifted {oracle.lifted[m].float().mean():.2f} (n={int(m.sum())})")
for i, f in enumerate(FRUITS):
    m = target == i
    print(f"  {f:10s} flange-obj at close {[round(v, 3) for v in oracle.d_close[m].mean(0).tolist()]} "
          f"descend steps {oracle.t_desc[m].float().mean():.1f} grip at lift {oracle.grip_closed[m].mean():.2f} z0 {oracle.z0[m].mean():.3f}")
fail = oracle.lifted & ~succ1
print(f"lifted but failed: {int(fail.sum())}; of those dropped in transport {int((fail & oracle.dropped).sum())}")
for e in fail.nonzero().flatten().tolist()[:8]:
    print(f"  env {e} {FRUITS[target[e]]}: dropped {bool(oracle.dropped[e])} obj xy at release {[round(v, 3) for v in oracle.release_xy[e].tolist()]} "
          f"final {[round(v, 3) for v in end1[e, target[e], :3].tolist()]}")
print("final phase counts", torch.bincount(oracle.phase, minlength=7).tolist())

if args.cameras and args.out:
    from PIL import Image
    os.makedirs(args.out, exist_ok=True)
    for s, imgs in snap.items():
        for k, v in imgs.items():
            for e in range(min(n, 4)):
                Image.fromarray(v[e, ..., :3].cpu().numpy().astype("uint8")).save(f"{args.out}/{k}_env{e}_t{s}.png")
    print("saved images to", args.out)

# exact restore: restore start state, re-run the same deterministic oracle, compare
restore(env, state0, ids)
after = object_poses(env)
print(f"restore: max |pose - start| right after restore {(after - start).abs().max().item():.2e}")
end2 = run(env, oracle, args.steps)
bad = (end2[..., :3].abs() > 5).any(-1) | (end1[..., :3].abs() > 5).any(-1)
print("envs with a fruit >5m away (run1, run2):", (end1[..., :3].abs() > 5).any(-1).any(1).sum().item(),
      (end2[..., :3].abs() > 5).any(-1).any(1).sum().item(), "which:", bad.nonzero().tolist()[:10])
succ2 = in_bin(end2[ar, target], lo, hi)
dpos = (end2[..., :3] - end1[..., :3]).norm(dim=-1)
print(f"run2 success {succ2.float().mean():.3f}; outcome agreement {(succ1 == succ2).float().mean():.3f}; "
      f"final pos diff max {dpos.max().item():.2e} median {dpos.median().item():.2e}")

print(f"RESULT substeps={args.substeps} n={n} success={succ1.float().mean():.3f} rss_gb={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f}")
sys.stdout.flush()
os._exit(0)
