"""Tests for Kinematics, Validated Spawns, Absorbing Arrival, and Safety Filter Verification."""

import numpy as np
import pytest

from config import get_preset_config
from env import MultiUAVEnv
from env.geometry import is_point_valid_3d
from env.safety_filter import SafetyFilter


def test_standardized_physics_and_single_uav_guard():
    cfg = get_preset_config("benchmark")
    assert cfg.physics.v_max == 5.0
    assert cfg.physics.a_max == 2.0
    assert cfg.physics.delta_t == 0.5
    assert cfg.physics.reach_tolerance == 2.0
    assert cfg.physics.d_safe == 5.0

    cfg_bad = get_preset_config("benchmark", num_uavs=1)
    cfg_bad.perception.allow_single_uav_diagnostic = False
    with pytest.raises(ValueError):
        MultiUAVEnv(cfg_bad)


def test_curriculum_and_scenario_spawns_always_collision_free():
    cfg = get_preset_config("benchmark")
    env = MultiUAVEnv(cfg)
    spawn_margin = (cfg.physics.d_safe / 2.0) + cfg.physics.obstacle_margin
    modes = [
        "obstacle_free", "single_obstacle", "sparse", "eight_obstacles",
        "corridor", "opposing", "bottleneck", "dense", "default",
        "randomized", "unseen", "nav_general",
    ]
    for mode in modes:
        for ratio in (0.1, 0.5, 1.0):
            env.reset(seed=17, scenario_mode=mode, curriculum_ratio=ratio)
            for j in range(4):
                assert is_point_valid_3d(env.positions[j], env.active_obstacles, bounds=env.bounds, margin=spawn_margin)
                assert is_point_valid_3d(env.stations[j], env.active_obstacles, bounds=env.bounds, margin=spawn_margin)
                for k in range(j + 1, 4):
                    assert np.linalg.norm(env.positions[j] - env.positions[k]) >= cfg.physics.d_safe
                    assert np.linalg.norm(env.stations[j] - env.stations[k]) >= cfg.physics.d_safe


def test_acceleration_clamp_and_absorbing_arrival_lock():
    cfg = get_preset_config("empty")
    env = MultiUAVEnv(cfg)
    starts = {j: np.array([40.0 + 15.0 * j, 100.0, 50.0], dtype=np.float32) for j in range(4)}
    goals = {j: np.array([40.0 + 15.0 * j, 100.8, 50.0], dtype=np.float32) for j in range(4)}
    env.reset(seed=1, scenario_mode="obstacle_free", start_positions=starts, goal_positions=goals)

    # First step accelerates from rest -> speed bounded by a_max * delta_t = 1.0 m/s
    _, _, _, _, inf1 = env.step({j: np.array([0.0, 1.0, 0.0], dtype=np.float32) for j in range(4)})
    for j in range(4):
        assert np.linalg.norm(env.velocities[j]) <= cfg.physics.a_max * cfg.physics.delta_t + 1e-4
        assert env.arrived_flags[j] is True

    # Strong command away from goal MUST leave arrived UAV strictly frozen & yield 0 absorbing reward
    frozen_pos = {j: env.positions[j].copy() for j in range(4)}
    _, _, r_after, _, _ = env.step({j: np.array([1.0, -1.0, 1.0], dtype=np.float32) for j in range(4)})
    for j in range(4):
        assert np.allclose(env.positions[j], frozen_pos[j], atol=1e-6)
        assert np.allclose(env.velocities[j], 0.0, atol=1e-6)
    assert abs(r_after) < 1e-6


def test_safety_filter_sphere_ray_stop_and_final_verification():
    # Entry from outside sphere MUST stop along incoming ray before center (no t_entry=0 tunneling!)
    sphere_obs = [{"type": "sphere", "cx": 100.0, "cy": 100.0, "cz": 50.0, "radius": 10.0}]
    sf = SafetyFilter(obstacles=sphere_obs, d_safe=5.0, obstacle_margin=2.0)

    p0 = np.array([80.0, 100.0, 50.0], dtype=np.float32)  # 8m outside inflated sphere (eff_r=12 -> surface at x=88)
    p1 = np.array([115.0, 100.0, 50.0], dtype=np.float32) # Tries to tunnel straight through sphere!
    filtered, interv = sf.filter_trajectories({0: p1}, {0: p0}, enable_filter=True)
    assert interv > 0
    assert filtered[0][0] <= 88.5, f"UAV tunneled/jumped past entry side of sphere: x={filtered[0][0]}"
    assert sf.last_stats["safety_filter_verified"] is True
    assert sf.last_stats["actual_collisions"] == 0

    # With filter disabled, independent final collision verification MUST flag the actual collision
    _, _ = sf.filter_trajectories({0: p1}, {0: p0}, enable_filter=False)
    assert sf.last_stats["actual_obstacle_collisions"] == 1
    assert sf.last_stats["safety_filter_verified"] is False
