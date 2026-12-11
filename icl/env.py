"""Isaac Lab env construction and GT-state helpers for the DSRL search experiments.

The caller must start the app first (AppLauncher) and then call make_env().
Robot: DROID (Franka + Robotiq 2F-85), relative IK actions (dx, dy, dz, droll, dpitch, dyaw, grip).
No cameras unless cameras=True (language experiment runs camera-free).
"""
from pathlib import Path

import torch

TASK_FILE = str(Path(__file__).resolve().parent / "tasks" / "fruits_bin_task.py")
FRUITS = ["lemon", "lime", "orange", "avocado", "red_onion", "apple"]
CONTAINER = "grey_bin"

# Per-episode layout: fruits are assigned to a random permutation of these nominal slots plus xy jitter.
SLOTS_XY = torch.tensor([[x, y] for x in (0.40, 0.55) for y in (0.30, 0.16, 0.02)])
JITTER = 0.03


def make_env(num_envs: int, device: str = "cuda:0", cameras: bool = False, seed: int = 0):
    from robolab.constants import TASK_DIR
    from robolab.core.environments.factory import auto_discover_and_create_cfgs
    from robolab.core.environments.runtime import create_env
    from robolab.core.observations.observation_utils import generate_obs_cfg
    from robolab.robots.droid import DroidCfg, DroidRelIKActionCfg, ProprioceptionObservationCfg, contact_gripper
    from robolab.variations.lighting import SphereLightCfg

    camera_cfg = []
    obs_groups = {"proprio_obs": ProprioceptionObservationCfg()}
    if cameras:
        from robolab.core.observations.observation_utils import generate_image_obs_from_cameras
        from robolab.registrations.droid.camera_presets import LEFT_RIGHT

        camera_cfg = list(LEFT_RIGHT)
        obs_groups["image_obs"] = generate_image_obs_from_cameras(camera_cfg)()
    ObservationCfg = generate_obs_cfg(obs_groups)

    cfgs = auto_discover_and_create_cfgs(
        task_dir=TASK_DIR,
        tasks=TASK_FILE,
        env_prefix="Icl",
        env_postfix="",
        observations_cfg=ObservationCfg(),
        actions_cfg=DroidRelIKActionCfg(),
        robot_cfg=DroidCfg,
        camera_cfg=camera_cfg,
        lighting_cfg=SphereLightCfg,
        background_cfg=None,
        contact_gripper=contact_gripper,
        dt=1 / 120,
        render_interval=8,
        decimation=8,  # 15 Hz control
        seed=seed,
    )
    name = list(cfgs.keys())[0]
    env, env_cfg = create_env(name, device=device, num_envs=num_envs, use_fabric=True, seed=seed)
    return env, env_cfg


def object_poses(env) -> torch.Tensor:
    """(num_envs, n_obj, 7) env-local position + wxyz quat of the fruits, in FRUITS order."""
    origins = env.scene.env_origins
    out = []
    for name in FRUITS:
        d = env.scene[name].data
        out.append(torch.cat([d.root_pos_w - origins, d.root_quat_w], dim=-1))
    return torch.stack(out, dim=1)


def randomize_layout(env, env_ids: torch.Tensor, generator: torch.Generator | None = None):
    """Shuffle fruits over the nominal slots with xy jitter and random yaw; zero velocities."""
    n = len(env_ids)
    dev = env.device
    perm = torch.argsort(torch.rand(n, len(SLOTS_XY), generator=generator), dim=1)[:, : len(FRUITS)]
    xy = SLOTS_XY[perm] + (torch.rand(n, len(FRUITS), 2, generator=generator) * 2 - 1) * JITTER
    yaw = torch.rand(n, len(FRUITS), generator=generator) * 2 * torch.pi
    xy, yaw = xy.to(dev), yaw.to(dev)
    origins = env.scene.env_origins[env_ids]
    for i, name in enumerate(FRUITS):
        obj = env.scene[name]
        state = obj.data.default_root_state[env_ids].clone()
        state[:, 0:2] = xy[:, i] + origins[:, 0:2]
        state[:, 2] = state[:, 2] + origins[:, 2]
        state[:, 3] = torch.cos(yaw[:, i] / 2)
        state[:, 4:6] = 0.0
        state[:, 6] = torch.sin(yaw[:, i] / 2)
        state[:, 7:] = 0.0
        obj.write_root_state_to_sim(state, env_ids=env_ids)
