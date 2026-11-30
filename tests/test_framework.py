"""Framework End-to-End Physics, Aerodynamics, Reward Profiles, and Seeding Tests."""

import numpy as np

from config import get_preset_config
from env import MultiUAVEnv
from env.aerodynamics import AerodynamicsModel
from utils.device import set_global_seeds


def test_aerodynamics_power_and_energy():
    aero = AerodynamicsModel(v_max=5.0)
    p0 = aero.power(0.0)
    p5 = aero.power(5.0)
    assert p0 > 0.0 and p5 > 0.0
    assert abs(aero.energy(5.0, 0.5) - p5 * 0.5) < 1e-6


def test_reward_profiles_minimal_vs_shaped_and_determinism():
    for profile in ("minimal", "shaped"):
        cfg = get_preset_config("benchmark")
        cfg.rewards.reward_profile = profile
        set_global_seeds(42)
        e1 = MultiUAVEnv(cfg)
        o1, s1 = e1.reset(seed=99, scenario_mode="sparse")
        e2 = MultiUAVEnv(cfg)
        o2, s2 = e2.reset(seed=99, scenario_mode="sparse")

        assert np.allclose(s1, s2, atol=1e-6)
        act = {j: np.array([0.4, -0.3, 0.1], dtype=np.float32) for j in range(4)}
        no1, ns1, r1, d1, i1 = e1.step(act)
        no2, ns2, r2, d2, i2 = e2.step(act)
        assert abs(r1 - r2) < 1e-6
        assert np.allclose(no1[0], no2[0], atol=1e-6)
        if profile == "minimal":
            assert i1["reward_components"]["energy"] == 0.0
            assert i1["reward_components"]["smoothness"] == 0.0


def test_classical_baselines_step_and_speed_bounds():
    import numpy as np
    from config import get_preset_config
    from env import MultiUAVEnv, AStarGuidedEnv
    from models import HPABaseline, AStarBaseline, AStarORCABaseline, RRTStarBaseline, SAPFBaseline

    cfg = get_preset_config("benchmark")
    cfg.mappo.episode_length = 25

    for cls, guided in [
        (HPABaseline, True),
        (AStarBaseline, True),
        (AStarORCABaseline, False),
        (RRTStarBaseline, False),
        (SAPFBaseline, False),
    ]:
        if guided:
            ptype = "hpa" if cls is HPABaseline else "astar"
            env = AStarGuidedEnv(cfg=cfg, planner_type=ptype, residual_weight=0.0)
            obs, _ = env.reset(seed=42)
            actions = {j: np.zeros(3, dtype=np.float32) for j in range(env.num_uavs)}
            _, _, _, _, info = env.step(actions)
        else:
            env = MultiUAVEnv(cfg=cfg, has_path_context=False)
            obs, _ = env.reset(seed=42)
            ctrl = cls(env)
            ctrl.reset() if cls is not RRTStarBaseline else ctrl.reset(seed=42)
            actions = ctrl.select_actions(obs)
            _, _, _, _, info = env.step(actions)
        for j in range(env.num_uavs):
            assert float(np.linalg.norm(env.velocities[j])) <= cfg.physics.v_max + 1e-3


def test_marl_agents_rollout_and_update():
    import numpy as np
    import torch
    from config import get_preset_config
    from env import MultiUAVEnv
    from models import MAPPOAgent, IPPOAgent, MADDPGAgent, CPPOAgent

    cfg = get_preset_config("empty")
    cfg.mappo.episode_length = 12
    env = MultiUAVEnv(cfg=cfg, has_path_context=False)

    # MAPPO update check
    mappo = MAPPOAgent(obs_dim=env.obs_dim, state_dim=env.state_dim, num_uavs=4, hidden_dim=64, batch_size=4, device="cpu")
    before_mappo = [p.detach().clone() for p in mappo.actor.parameters()]
    obs, state = env.reset(seed=7)
    for _ in range(10):
        acts, logp = mappo.select_actions(obs)
        val = mappo.get_value(state)
        next_obs, next_state, rew, done, info = env.step(acts)
        mappo.buffer.add(obs, state, acts, logp, float(rew), bool(done), val, terminated=bool(done), was_arrived_dict=info["was_arrived"])
        obs, state = next_obs, next_state
    last_val = mappo.get_value(state)
    mappo.buffer.finish_episode(last_value=last_val, terminated=False)
    mappo.buffer.compute_returns_and_advantages()
    stats_mappo = mappo.update()
    assert np.isfinite(stats_mappo["policy_loss"])
    assert any(not torch.equal(a, b) for a, b in zip(before_mappo, mappo.actor.parameters()))

    # IPPO update check
    ippo = IPPOAgent(obs_dim=env.obs_dim, num_uavs=4, hidden_dim=64, batch_size=4, device="cpu")
    before_ippo = [p.detach().clone() for p in ippo.actor.parameters()]
    obs, _ = env.reset(seed=8)
    for _ in range(10):
        acts, logp = ippo.select_actions(obs)
        vals = ippo.get_values(obs)
        next_obs, _, rew, done, info = env.step(acts)
        ippo.buffer.add(obs, acts, logp, info["individual_rewards"], bool(done), vals, terminated=bool(done), active_mask_dict=info["was_arrived"])
        obs = next_obs
    last_vals_i = ippo.get_values(obs)
    ippo.buffer.finish_episode(last_values_dict=last_vals_i, terminated=False)
    ippo.buffer.compute_returns_and_advantages()
    stats_ippo = ippo.update()
    assert np.isfinite(stats_ippo["policy_loss"])
    assert any(not torch.equal(a, b) for a, b in zip(before_ippo, ippo.actor.parameters()))

    # CPPO update check
    cppo = CPPOAgent(state_dim=env.state_dim, num_uavs=4, hidden_dim=64, batch_size=4, device="cpu")
    obs, state = env.reset(seed=9)
    for _ in range(10):
        acts, acts_arr, logp = cppo.select_actions(state)
        val = cppo.get_value(state)
        next_obs, next_state, rew, done, info = env.step(acts)
        cppo.buffer.add(state, acts_arr, logp, float(rew), bool(done), val, terminated=bool(done), was_arrived_dict=info["was_arrived"])
        state = next_state
    last_val_c = cppo.get_value(state)
    cppo.buffer.finish_episode(last_value=last_val_c, terminated=False)
    cppo.buffer.compute_returns_and_advantages()
    stats_cppo = cppo.update()
    assert np.isfinite(stats_cppo["policy_loss"])

    # MADDPG update check
    maddpg = MADDPGAgent(obs_dim=env.obs_dim, state_dim=env.state_dim, num_uavs=4, hidden_dim=64, batch_size=4, device="cpu")
    obs, state = env.reset(seed=10)
    for _ in range(10):
        acts = maddpg.select_actions(obs, deterministic=False)
        next_obs, next_state, rew, done, info = env.step(acts)
        maddpg.buffer.add(obs, state, acts, float(rew), next_obs, next_state, bool(done), terminated=bool(done), was_arrived_dict=info["was_arrived"])
        obs, state = next_obs, next_state
    stats_ddpg = maddpg.update()
    assert np.isfinite(stats_ddpg["critic_loss"]) and np.isfinite(stats_ddpg["actor_loss"])


def test_device_manager_and_safe_checkpoint_roundtrip(tmp_path):
    from models import MAPPOAgent
    from utils.device import DeviceManager

    dev = DeviceManager.select_device("cpu")
    assert dev.type == "cpu"
    agent = MAPPOAgent(obs_dim=57, state_dim=134, num_uavs=4, hidden_dim=64, device="cpu")
    p = tmp_path / "ckpt.pt"
    agent.save_checkpoint(str(p), extra_metadata={"test_tag": 123})
    loaded = DeviceManager.safe_load_checkpoint(str(p), dev)
    assert loaded["schema_version"] == "nav_only_v1"
    assert loaded["extra_metadata"]["test_tag"] == 123


def test_continuous_swept_collision_and_peer_swap():
    import numpy as np
    from env.safety_filter import SafetyFilter

    sf = SafetyFilter(obstacles=[], d_safe=3.0, obstacle_margin=2.0, bounds=(0.0, 200.0, 0.0, 200.0, 0.0, 100.0))
    # Start cleanly separated at 4.0m > d_safe=3.0m, propose exact swap crossing at t=0.5
    cur = {0: np.array([10.0, 10.0, 20.0], dtype=np.float32), 1: np.array([14.0, 10.0, 20.0], dtype=np.float32)}
    vel = {0: np.array([5.0, 0.0, 0.0], dtype=np.float32), 1: np.array([-5.0, 0.0, 0.0], dtype=np.float32)}
    prop = {0: np.array([14.0, 10.0, 20.0], dtype=np.float32), 1: np.array([10.0, 10.0, 20.0], dtype=np.float32)}
    _, n_int = sf.filter_trajectories(prop, cur, enable_filter=True, prev_velocities=vel, v_max=5.0, a_max=2.0, delta_t=0.5)
    assert sf.last_stats["proposed_peer_collisions"] >= 1
    assert n_int >= 1
    assert sf.last_stats["actual_peer_collisions"] == 0


def test_gae_value_bootstrapping_on_truncation():
    import numpy as np
    from models.mappo import RolloutBuffer as MAPPORolloutBuffer
    from models.ippo import IPPORolloutBuffer

    buf_m = MAPPORolloutBuffer(num_uavs=1, obs_dim=4, state_dim=4)
    for _ in range(3):
        buf_m.add({0: np.zeros(4)}, np.zeros(4), {0: np.zeros(3)}, {0: 0.0}, 0.0, False, 1.0, terminated=False)
    buf_m.finish_episode(last_value=100.0, terminated=False)
    buf_m.compute_returns_and_advantages(last_value=0.0, gamma=0.99, gae_lambda=0.95)
    ret_trunc = float(buf_m.returns[-1])

    buf_t = MAPPORolloutBuffer(num_uavs=1, obs_dim=4, state_dim=4)
    for _ in range(3):
        buf_t.add({0: np.zeros(4)}, np.zeros(4), {0: np.zeros(3)}, {0: 0.0}, 0.0, True, 1.0, terminated=True)
    buf_t.finish_episode(last_value=100.0, terminated=True)
    buf_t.compute_returns_and_advantages(last_value=0.0, gamma=0.99, gae_lambda=0.95)
    ret_term = float(buf_t.returns[-1])
    assert ret_trunc > ret_term + 50.0

    buf_i = IPPORolloutBuffer(num_uavs=1, obs_dim=4)
    for _ in range(3):
        buf_i.add({0: np.zeros(4)}, {0: np.zeros(3)}, {0: 0.0}, {0: 0.0}, False, {0: 1.0}, terminated=False)
    buf_i.finish_episode(last_values_dict={0: 100.0}, terminated=False)
    buf_i.compute_returns_and_advantages(gamma=0.99, gae_lambda=0.95)
    assert float(buf_i.returns[-1][0]) > 50.0


def test_station_holding_and_arrived_energy_exclusion():
    import numpy as np
    import pytest
    from config import get_preset_config
    from env import MultiUAVEnv

    cfg = get_preset_config("empty")
    cfg.physics.num_uavs = 1
    cfg.perception.allow_single_uav_diagnostic = True
    env = MultiUAVEnv(cfg=cfg, has_path_context=False)
    env.reset(
        seed=1,
        start_positions={0: np.array([100.0, 100.0, 20.0], dtype=np.float32)},
        goal_positions={0: np.array([101.0, 100.0, 20.0], dtype=np.float32)},
    )
    _, _, _, done, _ = env.step({0: np.array([1.0, 0.0, 0.0], dtype=np.float32)})
    assert done and env.arrived_flags[0] is True
    # Simulated post-arrival station-hold step verifies zero translation/jerk and hover-only energy
    env.episode_end_reason = "running"
    prev_len = env.total_path_length[0]
    prev_jerk = env.cumulative_jerk_sum[0]
    _, _, _, _, info2 = env.step({0: np.array([1.0, 1.0, 0.0], dtype=np.float32)})
    assert np.allclose(env.velocities[0], 0.0)
    assert env.total_path_length[0] == prev_len
    assert env.cumulative_jerk_sum[0] == prev_jerk
    assert info2["was_arrived"][0] is True
    assert info2["per_uav_prop_energy"][0] == pytest.approx(env.aero.energy(0.0, cfg.physics.delta_t), rel=1e-5)


def test_safety_filter_respects_v_max_and_a_max_when_feasible():
    import numpy as np
    from env.safety_filter import SafetyFilter

    sf = SafetyFilter(obstacles=[], d_safe=3.0, obstacle_margin=2.0, bounds=(0.0, 200.0, 0.0, 200.0, 0.0, 100.0))
    cur = {0: np.array([20.0, 20.0, 20.0], dtype=np.float32)}
    vel = {0: np.array([0.0, 0.0, 0.0], dtype=np.float32)}
    # Extreme infeasible jump should be kinematically regularized to a_max * dt = 1.0 m/s
    prop = {0: np.array([25.0, 25.0, 25.0], dtype=np.float32)}
    safe_pos, _ = sf.filter_trajectories(prop, cur, enable_filter=True, prev_velocities=vel, v_max=5.0, a_max=2.0, delta_t=0.5)
    new_v = (safe_pos[0] - cur[0]) / 0.5
    assert float(np.linalg.norm(new_v)) <= 5.0 + 1e-4
    assert float(np.linalg.norm(new_v - vel[0])) <= 2.0 * 0.5 + 1e-4
    assert sf.last_stats["acceleration_limit_violations"] == 0


def test_3d_finite_cylinder_and_5tuple_sphere_clearance():
    import numpy as np
    from env.geometry import compute_min_obstacle_clearance_3d, normalize_obstacles

    obs = normalize_obstacles([
        [50.0, 50.0, 10.0, 30.0],           # cylinder height 30
        [100.0, 100.0, 40.0, 10.0, "sphere"],  # 5-tuple sphere centered at z=40, r=10
    ])
    # Point directly above cylinder top at z=40 is 10m clear
    c_above = compute_min_obstacle_clearance_3d(np.array([50.0, 50.0, 40.0]), (obs[0],), margin=0.0)
    assert abs(c_above - 10.0) < 1e-4
    # Point 15m east of sphere center -> 5m surface clearance
    c_sph = compute_min_obstacle_clearance_3d(np.array([115.0, 100.0, 40.0]), (obs[1],), margin=0.0)
    assert abs(c_sph - 5.0) < 1e-4
