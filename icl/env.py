"""Isaac Lab env construction and GT-state helpers for the DSRL search experiments.

The caller must start the app first (AppLauncher) and then call make_env().
Robot: DROID (Franka + Robotiq 2F-85), relative IK actions (dx, dy, dz, droll, dpitch, dyaw, grip).
No cameras unless cameras=True (language experiment runs camera-free).
"""
import os
from pathlib import Path

import torch

TASK_FILE = str(Path(__file__).resolve().parent / "tasks" / "fruits_bin_task.py")
FRUITS = ["lemon", "lime", "orange", "avocado", "red_onion", "apple"]
CONTAINER = "grey_bin"

# Per-episode layout: fruits are assigned to a random permutation of these nominal slots plus xy jitter.
# y kept >=0.08 so the open gripper clears the bin rim (y=-0.06) on the nearest row
SLOTS_XY = torch.tensor([[x, y] for x in (0.40, 0.55) for y in (0.34, 0.21, 0.08)])
JITTER = 0.03


def make_env(num_envs: int, device: str = "cuda:0", cameras: bool = False, seed: int = 0,
             substeps: int = 8, lean: bool = True):
    """Build the env. Control rate is fixed at 15 Hz; physics dt = 1 / (15 * substeps).

    lean=True drops RoboLab's eval machinery that training does not need and that dominates step time
    (profiled at 64 envs: pairwise object-object contact sensors ~25%, recorders ~12%): only the
    gripper-vs-all-fruits batch contact sensor is kept, and recorders are disabled.
    """
    from robolab.constants import TASK_DIR
    from robolab.core.environments.factory import auto_discover_and_create_cfgs
    from robolab.core.environments.runtime import create_env
    from robolab.core.observations.observation_utils import generate_obs_cfg
    from robolab.robots.droid import DroidCfg, DroidRelIKActionCfg, ProprioceptionObservationCfg, contact_gripper
    from robolab.variations.lighting import SphereLightCfg

    robot_cfg = DroidCfg
    if not cameras:
        from isaaclab.utils import configclass

        @configclass
        class DroidNoCamCfg(DroidCfg):
            wrist_cam = None  # DroidCfg always attaches a wrist camera; drop it for camera-free training

        robot_cfg = DroidNoCamCfg

    camera_cfg = []
    obs_groups = {"proprio_obs": ProprioceptionObservationCfg()}
    if cameras:
        from robolab.core.observations.observation_utils import generate_image_obs_from_cameras
        from robolab.registrations.droid.camera_presets import LEFT_RIGHT

        camera_cfg = list(LEFT_RIGHT)
        obs_groups["image_obs"] = generate_image_obs_from_cameras(camera_cfg)()
    ObservationCfg = generate_obs_cfg(obs_groups)

    auto_discover_and_create_cfgs(
        task_dir=TASK_DIR,
        tasks=TASK_FILE,
        env_prefix="Icl",
        env_postfix="",
        observations_cfg=ObservationCfg(),
        actions_cfg=DroidRelIKActionCfg(),
        robot_cfg=robot_cfg,
        camera_cfg=camera_cfg,
        lighting_cfg=SphereLightCfg,
        background_cfg=None,
        contact_gripper=contact_gripper,
        dt=1 / (15 * substeps),
        render_interval=substeps,
        decimation=substeps,  # 15 Hz control
        seed=seed,
    )
    name = "IclFruitsBinTask"  # env_prefix + task class name, as registered with gym
    if not lean:
        return create_env(name, device=device, num_envs=num_envs, use_fabric=True, seed=seed)

    # Same as runtime.create_env's string path, with the config trimmed before the env is built.
    import carb
    import gymnasium as gym
    import omni.usd
    from isaaclab.managers import RecorderManagerBaseCfg

    from robolab.core.environments.config import parse_env_cfg
    from robolab.core.utils.isaaclab_compat import prepare_env_cfg

    omni.usd.get_context().new_stage()
    carb.settings.get_settings().set_bool("/isaaclab/render/rtx_sensors", False)
    env_cfg = parse_env_cfg(name, device=device, seed=seed, num_envs=num_envs, use_fabric=True)
    # No contact sensors at all: the gripper-vs-fruits filtered sensor crashes PhysX setup (malloc: invalid
    # size) at >=512 envs. Grasp/lift are detected from gripper closure + object height instead.
    keep = {"gripper__all_objs"} if os.environ.get("ICL_CONTACT") else set()
    for key in list(vars(env_cfg.scene).keys()):
        if "__" in key and key not in keep:
            setattr(env_cfg.scene, key, None)
    env_cfg.recorders = RecorderManagerBaseCfg()
    env_cfg.episode_length_s = 1e7  # never let Isaac Lab auto-reset; episodes/attempts are managed by icl/attempts.py
    env_cfg.scene.env_spacing = float(os.environ.get("ICL_SPACING", env_cfg.scene.env_spacing))
    # RoboLab's PhysX buffers are sized for eval at a few envs. At 1024 envs the rigid patch buffer
    # overflowed (needed ~467k > 2^18 default; ~450 patches/env) and fruits fell through the table.
    physx = getattr(env_cfg.sim, "physx", None) or env_cfg.sim.physics
    per_env = 4096  # 2048 overflowed the contact buffer at 512 envs (needed ~1.05M > 2^20) -> CUDA crashes
    cap = 1 << max(20, (num_envs * per_env - 1).bit_length())
    physx.gpu_max_rigid_patch_count = cap
    physx.gpu_max_rigid_contact_count = cap
    physx.gpu_found_lost_pairs_capacity = cap
    physx.gpu_found_lost_aggregate_pairs_capacity = cap
    physx.gpu_total_aggregate_pairs_capacity = cap
    # RoboLab spawns the table (24 kg) and bin as dynamic bodies. Over repeated restores they start to drift and in
    # some envs fly off right after a restore (icl/diag_drift.py), success drops and step time grows ~2x within a
    # process. Make them kinematic (ICL_STATIC=0 keeps RoboLab's dynamic table / bin).
    if os.environ.get("ICL_STATIC", "1") == "1":
        import isaaclab.sim as sim_utils

        for key in ("table", CONTAINER):
            obj = getattr(env_cfg.scene, key, None)
            if obj is not None:
                rp = getattr(obj.spawn, "rigid_props", None) or sim_utils.RigidBodyPropertiesCfg()
                rp.kinematic_enabled = True
                obj.spawn.rigid_props = rp
    prepare_env_cfg(env_cfg)
    env = gym.make(name, cfg=env_cfg).unwrapped
    return env, env_cfg


def object_poses(env) -> torch.Tensor:
    """(num_envs, n_obj, 7) env-local position + wxyz quat of the fruits, in FRUITS order."""
    origins = env.scene.env_origins
    out = []
    for name in FRUITS:
        d = env.scene[name].data
        out.append(torch.cat([d.root_pos_w - origins, d.root_quat_w], dim=-1))
    return torch.stack(out, dim=1)


def sample_layout(n: int, generator: torch.Generator | None = None):
    """Random permutation of the nominal slots + xy jitter + yaw for each fruit: (xy (n, k, 2), yaw (n, k))."""
    perm = torch.argsort(torch.rand(n, len(SLOTS_XY), generator=generator), dim=1)[:, : len(FRUITS)]
    xy = SLOTS_XY[perm] + (torch.rand(n, len(FRUITS), 2, generator=generator) * 2 - 1) * JITTER
    yaw = torch.rand(n, len(FRUITS), generator=generator) * 2 * torch.pi
    return xy, yaw


def apply_layout(env, env_ids: torch.Tensor, xy, yaw, rest_z=None):
    """Place fruits at (xy, yaw), upright, at rest height rest_z (k,) if given (else the authored drop height)."""
    xy, yaw = xy.to(env.device), yaw.to(env.device)
    origins = env.scene.env_origins[env_ids]
    for i, name in enumerate(FRUITS):
        obj = env.scene[name]
        state = obj.data.default_root_state[env_ids].clone()
        state[:, 0:2] = xy[:, i] + origins[:, 0:2]
        state[:, 2] = (rest_z[i] if rest_z is not None else state[:, 2]) + origins[:, 2]
        state[:, 3] = torch.cos(yaw[:, i] / 2)
        state[:, 4:6] = 0.0
        state[:, 6] = torch.sin(yaw[:, i] / 2)
        state[:, 7:] = 0.0
        obj.write_root_state_to_sim(state, env_ids=env_ids)


def randomize_layout(env, env_ids: torch.Tensor, generator: torch.Generator | None = None, rest_z=None):
    """Shuffle fruits over the nominal slots with xy jitter and random yaw; zero velocities."""
    xy, yaw = sample_layout(len(env_ids), generator)
    apply_layout(env, env_ids, xy, yaw, rest_z)
