"""Tests for Kinematics, Validated Spawns, Absorbing Arrival, and Safety Filter Verification."""

import numpy as np
import pytest

from config import get_preset_config
from env import MultiUAVEnv
from env.geometry import is_point_valid_3d, segment_min_obstacle_clearance_3d, segment_to_segment_min_distance_3d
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


def test_continuous_segment_clearance_and_kinematic_verification():
    # Two agents swap endpoints across t=0.5 passing at distance 0m (< d_safe=5m), though endpoints are 20m apart!
    a0, a1 = np.array([90.0, 100.0, 50.0], dtype=np.float32), np.array([110.0, 100.0, 50.0], dtype=np.float32)
    b0, b1 = np.array([110.0, 100.0, 50.0], dtype=np.float32), np.array([90.0, 100.0, 50.0], dtype=np.float32)
    assert segment_to_segment_min_distance_3d(a0, a1, b0, b1) < 1e-4

    # Tangent graze along obstacle cylinder at midpoint (endpoint clearances > 5m, mid clearance < 2m!)
    cyl = [(100.0, 100.0, 10.0, 80.0)]
    q0, q1 = np.array([85.0, 111.5, 50.0], dtype=np.float32), np.array([115.0, 111.5, 50.0], dtype=np.float32)
    mid_c = segment_min_obstacle_clearance_3d(q0, q1, cyl, margin=0.0)
    assert abs(mid_c - 1.5) < 0.05, f"Expected continuous min clearance ~1.5m, got {mid_c}"

    sf = SafetyFilter(obstacles=cyl, d_safe=5.0, obstacle_margin=2.0)
    prev_vels = {0: np.array([5.0, 0.0, 0.0], dtype=np.float32)}
    p0_stop = np.array([80.0, 100.0, 50.0], dtype=np.float32)
    p1_stop = np.array([80.0, 100.0, 50.0], dtype=np.float32)
    # 5 m/s -> 0 m/s in 0.5s = 10 m/s^2 > a_max=2 m/s^2 must be flagged by kinematic limit check!
    stats = sf.verify_final_positions(
        {0: p1_stop}, {0: p0_stop}, prev_velocities=prev_vels, v_max=5.0, a_max=2.0, delta_t=0.5, interventions=1
    )
    assert stats["acceleration_limit_violations"] == 1
    assert stats["emergency_braking_events"] == 1
    assert stats["kinematic_limits_verified"] is False
    assert abs(stats["max_executed_accel"] - 10.0) < 1e-3


def test_arrival_physical_braking_and_collision_free_success_separation():
    """Verify kinematic braking on fast arrival and separation of arrival vs collision-free success."""
    # 1. Physical braking on arrival: approaching goal at > a_max*dt must decelerate smoothly within a_max
    cfg_brake = get_preset_config("empty")
    env_brake = MultiUAVEnv(cfg_brake)
    starts_b = {
        0: np.array([40.0, 100.0, 50.0], dtype=np.float32),
        1: np.array([80.0, 100.0, 50.0], dtype=np.float32),
        2: np.array([40.0, 40.0, 50.0], dtype=np.float32),
        3: np.array([160.0, 160.0, 50.0], dtype=np.float32),
    }
    goals_b = {
        0: np.array([43.0, 100.0, 50.0], dtype=np.float32),
        1: np.array([80.0, 100.0, 50.0], dtype=np.float32),
        2: np.array([40.0, 40.0, 50.0], dtype=np.float32),
        3: np.array([160.0, 160.0, 50.0], dtype=np.float32),
    }
    env_brake.reset(seed=1, scenario_mode="obstacle_free", start_positions=starts_b, goal_positions=goals_b)
    # Step 1: v0=1.0, x=40.5. Step 2: v0=2.0 (> max_dv=1.0), x=41.5 -> arrived!
    for _ in range(2):
        _, _, _, _, inf_b = env_brake.step({
            0: np.array([1.0, 0.0, 0.0], dtype=np.float32),
            1: np.zeros(3, dtype=np.float32),
            2: np.zeros(3, dtype=np.float32),
            3: np.zeros(3, dtype=np.float32),
        })
        assert inf_b["kinematic_limits_verified"] is True
    assert env_brake.arrived_flags[0] is True
    assert abs(float(env_brake.velocities[0][0]) - 2.0) < 1e-4

    # Step 3 & 4: stop_on_arrival must smoothly brake 2.0 -> 1.0 -> 0.0 within a_max=2.0 m/s^2
    _, _, _, _, inf_b3 = env_brake.step({j: np.array([-1.0, 0.0, 0.0], dtype=np.float32) for j in range(4)})
    assert inf_b3["kinematic_limits_verified"] is True
    assert inf_b3["max_executed_accel"] <= cfg_brake.physics.a_max + 1e-3
    assert abs(float(env_brake.velocities[0][0]) - 1.0) < 1e-4

    _, _, _, _, inf_b4 = env_brake.step({j: np.array([-1.0, 0.0, 0.0], dtype=np.float32) for j in range(4)})
    assert inf_b4["kinematic_limits_verified"] is True
    assert env_brake.arrived_flags[0] is True
    assert np.allclose(env_brake.velocities[0], 0.0, atol=1e-4)

    # 2. Collision-free fleet success must stay False when fleet arrives after/during a peer collision
    cfg = get_preset_config("empty")
    cfg.physics.enable_safety_filter = False
    env = MultiUAVEnv(cfg)
    starts = {
        0: np.array([96.0, 100.0, 50.0], dtype=np.float32),
        1: np.array([104.0, 100.0, 50.0], dtype=np.float32),
        2: np.array([40.0, 40.0, 50.0], dtype=np.float32),
        3: np.array([160.0, 160.0, 50.0], dtype=np.float32),
    }
    goals = {
        0: np.array([104.0, 100.0, 50.0], dtype=np.float32),
        1: np.array([96.0, 100.0, 50.0], dtype=np.float32),
        2: np.array([40.0, 40.0, 50.0], dtype=np.float32),
        3: np.array([160.0, 160.0, 50.0], dtype=np.float32),
    }
    env.reset(seed=2, scenario_mode="obstacle_free", start_positions=starts, goal_positions=goals)

    inf = {}
    for _ in range(10):
        acts = {}
        for j in range(4):
            direction = env.stations[j] - env.positions[j]
            d = float(np.linalg.norm(direction))
            acts[j] = (direction / d).astype(np.float32) if d > 1e-3 else np.zeros(3, dtype=np.float32)
        _, _, _, _, inf = env.step(acts)
        if inf.get("fleet_arrived"):
            break

    assert inf["fleet_arrived"] is True
    assert inf["actual_peer_collisions"] >= 1
    assert inf["collision_free_fleet_success"] is False
    assert inf["fleet_mission_success"] is False

