"""Tests for Local 3D Receptive Field, Pure RL Non-Leakage, and Critic State Completeness."""

import numpy as np

from config import get_preset_config
from env import AStarGuidedEnv, MultiUAVEnv
from env.observation_builder import NavigationObservationSpec


def test_navigation_observation_and_critic_dimensions():
    spec_pure = NavigationObservationSpec(num_uavs=4, has_path_context=False)
    assert spec_pure.obs_dim == 57
    assert spec_pure.critic_state_dim == 137

    spec_guided = NavigationObservationSpec(num_uavs=4, has_path_context=True)
    assert spec_guided.obs_dim == 72
    assert spec_guided.critic_state_dim == 197

    env_p = MultiUAVEnv(get_preset_config("benchmark"), has_path_context=False)
    o_p, s_p = env_p.reset(seed=7)
    assert o_p[0].shape == (57,) and s_p.shape == (137,)

    env_g = AStarGuidedEnv(get_preset_config("benchmark"), planner_type="hpa")
    o_g, s_g = env_g.reset(seed=7)
    assert o_g[0].shape == (72,) and s_g.shape == (197,)


def test_local_sensing_radius_masks_distant_obstacles_and_peers():
    cfg = get_preset_config("empty", num_uavs=4)
    cfg.perception.sensing_radius = 25.0
    env = MultiUAVEnv(cfg, has_path_context=False)

    # Place tall cylinder 80m away and another short obstacle below UAV z=50 (z_max=15 -> 35m vertical gap > 25m!)
    obs_test = [
        (180.0, 180.0, 10.0, 90.0),
        (25.0, 25.0, 8.0, 15.0),
    ]
    starts = {
        0: np.array([25.0, 25.0, 50.0], dtype=np.float32),
        1: np.array([40.0, 25.0, 50.0], dtype=np.float32),  # 15m <= 25m -> visible
        2: np.array([160.0, 25.0, 50.0], dtype=np.float32), # 135m > 25m -> masked
        3: np.array([25.0, 160.0, 50.0], dtype=np.float32), # 135m > 25m -> masked
    }
    goals = {j: np.array([100.0, 100.0 + 10 * j, 50.0], dtype=np.float32) for j in range(4)}
    obs, _ = env.reset(seed=1, start_positions=starts, goal_positions=goals, obstacles=obs_test)

    v0 = obs[0]
    # Header = 16 dims; Obstacle block [16:31]: 3 obstacles x 5 feats -> visibility flag at +4
    obs_vis = [v0[16 + 5 * m + 4] for m in range(3)]
    assert all(f == 0.0 for f in obs_vis), f"Expected 0 visible obstacles (>25m height/dist), got {obs_vis}"

    # Tangent block [31:33] -> zero when no sensed obstacles
    assert np.allclose(v0[31:33], 0.0)

    # Peer block [33:57]: 3 peers x 8 feats -> peer #1 (offset 1, +15m on X -> +0.6 norm) visible, #2 & #3 masked!
    assert np.allclose(v0[33:36], [0.6, 0.0, 0.0])
    peer_vis = [v0[33 + 8 * p + 7] for p in range(3)]
    assert peer_vis == [1.0, 0.0, 0.0], f"Unexpected peer visibility masks: {peer_vis}"


def test_pure_mappo_has_zero_path_guidance_leakage():
    cfg = get_preset_config("benchmark", num_uavs=4)
    env_p = MultiUAVEnv(cfg, has_path_context=False)
    o_p, _ = env_p.reset(seed=7)
    assert not hasattr(env_p, "reference_actions")
    assert not hasattr(env_p, "global_paths")
    assert len(o_p[0]) == env_p.obs_spec.base_obs_dim == 57
