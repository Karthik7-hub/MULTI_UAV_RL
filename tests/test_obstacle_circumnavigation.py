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
