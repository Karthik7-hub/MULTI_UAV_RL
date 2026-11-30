"""Tests for 4-UAV Obstacle Circumnavigation Across Classical & Cooperative Planners."""

from config import get_preset_config
from env import MultiUAVEnv
from models import AStarBaseline, AStarORCABaseline, HPABaseline, RRTStarBaseline, SAPFBaseline


def test_astar_hpa_and_orca_navigate_benchmark_collision_free():
    for name, builder in [
        ("astar", lambda e: AStarBaseline(e, planner_type="astar")),
        ("hpa", lambda e: HPABaseline(e)),
        ("astar_orca", lambda e: AStarORCABaseline(e)),
    ]:
        cfg = get_preset_config("benchmark")
        env = MultiUAVEnv(cfg)
        agent = builder(env)
        obs, _ = env.reset(seed=7)
        agent.reset()

        last_info = {}
        for _ in range(cfg.mappo.episode_length):
            obs, _, _, done, last_info = env.step(agent.select_actions(obs))
            if done:
                break

        assert last_info["fleet_mission_success"] is True, f"{name} failed benchmark arrival"
        assert env.episode_actual_collisions == 0, f"{name} collided on benchmark"
        assert last_info["safety_filter_verified"] is True


def test_planners_handle_single_obstacle_and_spheres():
    for preset in ("single_obstacle", "spheres"):
        cfg = get_preset_config(preset)
        env = MultiUAVEnv(cfg)
        for cls in (HPABaseline, AStarORCABaseline, RRTStarBaseline, SAPFBaseline):
            obs, _ = env.reset(seed=11)
            agent = cls(env)
            agent.reset()
            for _ in range(60):
                obs, _, _, done, _ = env.step(agent.select_actions(obs))
                if done:
                    break
            assert env.episode_actual_collisions == 0, f"{cls.__name__} collided on {preset}"


def test_orca_head_on_symmetry_breaking_and_pass():
    import numpy as np
    from config import get_preset_config
    from env import MultiUAVEnv
    from models import AStarORCABaseline

    cfg = get_preset_config("empty")
    cfg.mappo.episode_length = 80
    env = MultiUAVEnv(cfg=cfg, has_path_context=False)
    obs, _ = env.reset(
        seed=42,
        start_positions={
            0: np.array([20.0, 100.0, 20.0], dtype=np.float32),
            1: np.array([100.0, 100.0, 20.0], dtype=np.float32),
            2: np.array([20.0, 40.0, 20.0], dtype=np.float32),
            3: np.array([20.0, 160.0, 20.0], dtype=np.float32),
        },
        goal_positions={
            0: np.array([100.0, 100.0, 20.0], dtype=np.float32),
            1: np.array([20.0, 100.0, 20.0], dtype=np.float32),
            2: np.array([100.0, 40.0, 20.0], dtype=np.float32),
            3: np.array([100.0, 160.0, 20.0], dtype=np.float32),
        },
    )
    ctrl = AStarORCABaseline(env)
    ctrl.reset()
    for _ in range(cfg.mappo.episode_length):
        acts = ctrl.select_actions(obs)
        obs, _, _, done, _ = env.step(acts)
        if done:
            break
    assert env.episode_actual_collisions == 0
    assert all(env.arrived_flags.values()), f"ORCA head-on failed: arrived={env.arrived_flags}"


def test_obstacle_outward_normal_cylinders_and_spheres():
    import numpy as np
    from env.geometry import obstacle_outward_normal_3d, normalize_obstacles

    obs = normalize_obstacles([
        [50.0, 50.0, 10.0, 40.0],
        {"type": "sphere", "cx": 100.0, "cy": 100.0, "cz": 30.0, "radius": 10.0},
    ])
    _, n_cyl_side = obstacle_outward_normal_3d(np.array([62.0, 50.0, 20.0]), obs[0])
    _, n_cyl_top = obstacle_outward_normal_3d(np.array([50.0, 50.0, 42.0]), obs[0])
    _, n_sph = obstacle_outward_normal_3d(np.array([100.0, 112.0, 30.0]), obs[1])
    assert np.allclose(n_cyl_side, [1.0, 0.0, 0.0], atol=1e-4)
    assert np.allclose(n_cyl_top, [0.0, 0.0, 1.0], atol=1e-4)
    assert np.allclose(n_sph, [0.0, 1.0, 0.0], atol=1e-4)


def test_sapf_detours_around_single_cylinder():
    import numpy as np
    from config import get_preset_config
    from env import MultiUAVEnv
    from models import SAPFBaseline

    cfg = get_preset_config("empty")
    cfg.physics.num_uavs = 1
    cfg.perception.allow_single_uav_diagnostic = True
    cfg.airspace.obstacles = [{"type": "cylinder", "cx": 100.0, "cy": 100.0, "radius": 14.0, "height": 80.0}]
    cfg.mappo.episode_length = 140
    env = MultiUAVEnv(cfg=cfg, has_path_context=False)
    obs, _ = env.reset(
        seed=5,
        start_positions={0: np.array([50.0, 100.0, 20.0], dtype=np.float32)},
        goal_positions={0: np.array([150.0, 100.0, 20.0], dtype=np.float32)},
    )
    sapf = SAPFBaseline(env)
    sapf.reset()
    max_lat = 0.0
    for _ in range(cfg.mappo.episode_length):
        acts = sapf.select_actions(obs)
        obs, _, _, done, _ = env.step(acts)
        max_lat = max(max_lat, abs(float(env.positions[0][1]) - 100.0))
        if done:
            break
    assert env.episode_actual_collisions == 0
    assert max_lat > 5.0
    assert env.arrived_flags[0] is True


def test_astar_and_hpa_4uav_complete_spheres_and_benchmark():
    import numpy as np
    from config import get_preset_config
    from env import AStarGuidedEnv

    for preset in ("benchmark", "spheres"):
        for ptype in ("hpa", "astar"):
            cfg = get_preset_config(preset)
            env = AStarGuidedEnv(cfg=cfg, planner_type=ptype, residual_weight=0.0)
            env.reset(seed=42)
            for _ in range(cfg.mappo.episode_length):
                _, _, _, done, _ = env.step({j: np.zeros(3, dtype=np.float32) for j in range(4)})
                if done:
                    break
            assert all(env.arrived_flags.values()), f"{ptype} failed on {preset}: {env.arrived_flags}"
            assert env.episode_actual_collisions == 0
