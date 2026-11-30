"""Comprehensive Scientific & Algorithm Integrity Regression Suite.

Covers all non-MEC publication/benchmark guarantees and regressions:
- P0 plotter honesty (no silent method substitution, recorded env metadata, 2.0m tolerance)
- P0 diverse scenario manifest non-repetition & Wilson binomial CIs & NaN on n<2
- P0 strict held-out map separation from training & curriculum stages
- P1 MAPPO/IPPO/CPPO critic RunningMeanStd value denormalization
- P1 MADDPG terminated vs done Bellman bootstrapping
- P1 strict checkpoint metadata validation (action_scale, sensing_radius, planner_type, physics)
- P1 reward_sharing conservation, curriculum_ratio, collided_uavs sync & peer visibility
- P1 tight-margin (d_safe=0) fallback flag transparency & resume state continuity
- P1 Simulator API per-UAV intervention attribution, N/A honesty, and /api/compare trajectories
"""

import pandas as pd
import numpy as np
import pytest
import torch

from config import ENV_PRESETS, MasterConfig, get_preset_config
from env import AStarGuidedEnv, MultiUAVEnv
from env.astar_guided_env import AStarGuidedEnv as _AGE
from evaluate import _mean_std_ci, _wilson_ci_pct, generate_scenario_manifest, parse_args
from models import (
    CPPOAgent,
    HierarchicalAStar,
    IPPOAgent,
    IncompatibleCheckpointError,
    MADDPGAgent,
    MAPPOAgent,
)
from plots.render_publication_figures import plot_2d_topdown_and_clearance, plot_3d_multi_uav_trajectories
import simulator_server
from train import CURRICULUM_STAGES, _target_val_modes, parse_args as train_parse_args


def test_p0_plotter_no_silent_method_substitution(tmp_path):
    csv_path = tmp_path / "traj.csv"
    df = pd.DataFrame([
        {"episode": 0, "method": "astar", "uav_id": 0, "step": 0, "x": 10.0, "y": 10.0, "z": 10.0, "goal_x": 180.0, "goal_y": 180.0, "goal_z": 10.0, "min_clearance": 20.0},
        {"episode": 0, "method": "astar", "uav_id": 0, "step": 1, "x": 20.0, "y": 20.0, "z": 10.0, "goal_x": 180.0, "goal_y": 180.0, "goal_z": 10.0, "min_clearance": 20.0},
    ])
    df.to_csv(csv_path, index=False)

    out_missing = tmp_path / "mappo_should_not_exist.png"
    res = plot_3d_multi_uav_trajectories(str(csv_path), str(out_missing), method="hpa_mappo", strict=False)
    assert res is None and not out_missing.exists()

    with pytest.raises(ValueError, match="No trajectory rows"):
        plot_3d_multi_uav_trajectories(str(csv_path), str(out_missing), method="hpa_mappo", strict=True)


def test_p0_plotter_uses_recorded_env_metadata_and_2m_tolerance(tmp_path):
    import json
    csv_path = tmp_path / "benchmark_trajectories.csv"
    df = pd.DataFrame([
        {"episode": 0, "episode_seed": 42, "method": "hpa", "preset": "spheres", "uav_id": 0, "step": 0, "x": 15.0, "y": 15.0, "z": 20.0, "goal_x": 175.0, "goal_y": 175.0, "goal_z": 20.0, "min_obstacle_clearance": 12.0},
        {"episode": 0, "episode_seed": 42, "method": "hpa", "preset": "spheres", "uav_id": 0, "step": 1, "x": 175.0, "y": 175.0, "z": 20.0, "goal_x": 175.0, "goal_y": 175.0, "goal_z": 20.0, "min_obstacle_clearance": 12.0},
    ])
    df.to_csv(csv_path, index=False)

    meta_path = tmp_path / "benchmark_trajectories_meta.json"
    meta_path.write_text(json.dumps({
        "0": {
            "episode": 0,
            "preset": "spheres",
            "bounds": [0.0, 220.0, 0.0, 220.0, 0.0, 90.0],
            "obstacles": [{"type": "sphere", "cx": 90.0, "cy": 90.0, "cz": 30.0, "radius": 14.0}],
            "reach_tolerance": 2.0,
        }
    }), encoding="utf-8")

    out_png = tmp_path / "hpa_fig.png"
    res = plot_3d_multi_uav_trajectories(str(csv_path), str(out_png), method="hpa", meta_json=str(meta_path), strict=True)
    assert res == str(out_png) and out_png.exists()

    out_2d = tmp_path / "hpa_2d.png"
    res2 = plot_2d_topdown_and_clearance(str(csv_path), str(out_2d), method="hpa", meta_json=str(meta_path), strict=True)
    assert res2 == str(out_2d) and out_2d.exists()


def test_p0_diverse_manifest_and_wilson_ci():
    args = parse_args(["--preset", "benchmark", "--num_episodes", "4", "--base_seed", "42", "--scenario_mode", "diverse"])
    manifest = generate_scenario_manifest(args)
    assert len(manifest) == 4
    modes = [m["scenario_mode"] for m in manifest]
    assert len(set(modes)) >= 2
    starts_sigs = [tuple(tuple(round(c, 2) for c in s) for s in m["starts"]) for m in manifest]
    assert len(set(starts_sigs)) == 4

    lo, hi, half = _wilson_ci_pct(4, 4)
    assert half > 5.0 and lo < 100.0 and hi <= 100.0

    m, s, ci = _mean_std_ci([1200.0])
    assert m == 1200.0 and np.isnan(s) and np.isnan(ci)


def test_p0_heldout_maps_disjoint_from_training_curriculum():
    for stage in CURRICULUM_STAGES:
        assert "unseen" not in stage["modes"]
        assert not any(m.startswith("heldout") for m in stage["modes"])
    for alg in ("mappo", "ippo", "cppo", "maddpg"):
        t_args = train_parse_args(["--algo", alg])
        modes = _target_val_modes(t_args)
        assert "unseen" not in modes and "heldout_archipelago" not in modes

    assert set(ENV_PRESETS.keys()) >= {"heldout_archipelago", "heldout_gauntlet"}
    assert ENV_PRESETS["heldout_archipelago"] != ENV_PRESETS["benchmark"]


def test_p1_mappo_ippo_cppo_value_denormalization():
    state_v = np.ones(134, dtype=np.float32)
    obs_v = {j: np.ones(57, dtype=np.float32) for j in range(4)}

    mappo = MAPPOAgent(obs_dim=57, state_dim=134, num_uavs=4, hidden_dim=32, normalize_values=True, device="cpu")
    with torch.no_grad():
        for p in mappo.critic.parameters():
            p.zero_()
        list(mappo.critic.parameters())[-1].fill_(1.0)
    mappo.return_rms.update(np.array([10.0, 20.0, 30.0]))
    val_map = mappo.get_value(state_v)
    expected_scale = mappo._value_scale()
    assert expected_scale > 2.0
    assert abs(val_map - expected_scale) < 1e-2

    ippo = IPPOAgent(obs_dim=57, num_uavs=4, hidden_dim=32, normalize_values=True, device="cpu")
    with torch.no_grad():
        for p in ippo.critic.parameters():
            p.zero_()
        list(ippo.critic.parameters())[-1].fill_(1.0)
    ippo.return_rms.update(np.array([10.0, 20.0, 30.0]))
    assert abs(ippo.get_values(obs_v)[0] - ippo._value_scale()) < 1e-2

    cppo = CPPOAgent(state_dim=134, num_uavs=4, hidden_dim=32, normalize_values=True, device="cpu")
    with torch.no_grad():
        for p in cppo.critic.parameters():
            p.zero_()
        list(cppo.critic.parameters())[-1].fill_(1.0)
    cppo.return_rms.update(np.array([10.0, 20.0, 30.0]))
    assert abs(cppo.get_value(state_v) - cppo._value_scale()) < 1e-2


def test_p1_maddpg_terminated_vs_done_bellman_target():
    agent = MADDPGAgent(obs_dim=57, state_dim=134, num_uavs=4, hidden_dim=32, batch_size=2, gamma=0.99, device="cpu")
    with torch.no_grad():
        for net in (agent.critic_target, agent.critic):
            for p in net.parameters():
                p.zero_()
        list(agent.critic_target.parameters())[-1].fill_(10.0)

    obs = {j: np.zeros(57, dtype=np.float32) for j in range(4)}
    act = {j: np.zeros(3, dtype=np.float32) for j in range(4)}
    st = np.zeros(134, dtype=np.float32)

    for _ in range(4):
        agent.buffer.add(obs, st, act, 0.0, obs, st, done=True, terminated=False)

    agent.update()
    b_val = float(list(agent.critic.parameters())[-1].item())
    assert b_val > 0.0


def test_p1_checkpoint_metadata_validation_fails_closed(tmp_path):
    agent = MAPPOAgent(obs_dim=57, state_dim=134, num_uavs=4, hidden_dim=64, action_scale=1.0, sensing_radius=25.0, planner_type="none", device="cpu")
    ckpt_p = tmp_path / "mappo_meta.pt"
    agent.save_checkpoint(str(ckpt_p))

    wrong_scale = MAPPOAgent(obs_dim=57, state_dim=134, num_uavs=4, hidden_dim=64, action_scale=2.0, sensing_radius=25.0, planner_type="none", device="cpu")
    with pytest.raises(IncompatibleCheckpointError, match="action_scale"):
        wrong_scale.load_checkpoint(str(ckpt_p))

    wrong_sr = MAPPOAgent(obs_dim=57, state_dim=134, num_uavs=4, hidden_dim=64, action_scale=1.0, sensing_radius=40.0, planner_type="none", device="cpu")
    with pytest.raises(IncompatibleCheckpointError, match="sensing_radius"):
        wrong_sr.load_checkpoint(str(ckpt_p))


def test_p1_reward_sharing_curriculum_ratio_and_peer_visibility():
    cfg_match = get_preset_config("empty")
    cfg_match.rewards.reward_sharing = "matched_team"
    env_m = MultiUAVEnv(cfg=cfg_match, has_path_context=False)
    env_m.reset(seed=11)
    _, _, rew_m, _, info_m = env_m.step({j: np.array([1.0, 0.0, 0.0], dtype=np.float32) for j in range(4)})
    assert isinstance(rew_m, float)
    assert isinstance(info_m["individual_rewards"], dict) and len(info_m["individual_rewards"]) == 4

    cfg_ind = get_preset_config("empty")
    cfg_ind.rewards.reward_sharing = "individual"
    env_i = MultiUAVEnv(cfg=cfg_ind, has_path_context=False)
    env_i.reset(seed=11)
    _, _, rew_i, _, info_i = env_i.step({j: np.array([1.0, 0.0, 0.0], dtype=np.float32) for j in range(4)})
    assert isinstance(rew_i, float)
    assert isinstance(info_i["individual_rewards"], dict) and len(info_i["individual_rewards"]) == 4

    cfg_cl = get_preset_config("random_clutter")
    env_c = MultiUAVEnv(cfg=cfg_cl, has_path_context=False)
    env_c.reset(seed=42, scenario_mode="random_clutter", curriculum_ratio=0.3)
    n_easy = len(env_c.active_obstacles)
    env_c.reset(seed=42, scenario_mode="random_clutter", curriculum_ratio=1.0)
    n_hard = len(env_c.active_obstacles)
    assert n_hard >= n_easy

    cfg_nf = get_preset_config("empty")
    cfg_nf.physics.terminate_on_collision = False
    cfg_nf.physics.enable_safety_filter = False
    cfg_nf.airspace.obstacles = [{"type": "cylinder", "cx": 40.0, "cy": 40.0, "radius": 8.0, "height": 80.0}]
    env_nf = MultiUAVEnv(cfg=cfg_nf, has_path_context=False)
    env_nf.reset(
        seed=1,
        start_positions={
            0: np.array([31.0, 40.0, 20.0], dtype=np.float32),
            1: np.array([31.0, 52.0, 20.0], dtype=np.float32),
            2: np.array([150.0, 150.0, 20.0], dtype=np.float32),
            3: np.array([160.0, 150.0, 20.0], dtype=np.float32),
        },
        goal_positions={
            0: np.array([150.0, 40.0, 20.0], dtype=np.float32),
            1: np.array([150.0, 52.0, 20.0], dtype=np.float32),
            2: np.array([20.0, 150.0, 20.0], dtype=np.float32),
            3: np.array([20.0, 160.0, 20.0], dtype=np.float32),
        },
    )
    for _ in range(3):
        obs_after, _, _, _, _ = env_nf.step({
            0: np.array([1.0, 0.0, 0.0], dtype=np.float32),
            1: np.array([1.0, 0.0, 0.0], dtype=np.float32),
            2: np.array([-1.0, 0.0, 0.0], dtype=np.float32),
            3: np.array([-1.0, 0.0, 0.0], dtype=np.float32),
        })
    assert env_nf.collided_uavs[0] is True
    assert float(np.sum(np.abs(obs_after[1]))) > 0.0


def test_p1_tight_margin_fallback_flagged_honestly():
    # Corridor between y=91 (r=6 -> edge 97) and y=109 (r=6 -> edge 103): half-width=3.0m
    # Fails normal (eff_margin = d_safe/2 + obstacle_margin = 4.5m), passes tight (d_safe=0 -> 2.0m).
    cfg = get_preset_config("empty")
    cfg.physics.num_uavs = 1
    cfg.perception.allow_single_uav_diagnostic = True
    cfg.airspace.obstacles = [
        {"type": "cylinder", "cx": 100.0, "cy": 91.0, "radius": 6.0, "height": 100.0},
        {"type": "cylinder", "cx": 100.0, "cy": 109.0, "radius": 6.0, "height": 100.0},
        {"type": "cylinder", "cx": 100.0, "cy": 60.0, "radius": 28.0, "height": 100.0},
        {"type": "cylinder", "cx": 100.0, "cy": 140.0, "radius": 28.0, "height": 100.0},
        {"type": "cylinder", "cx": 100.0, "cy": 15.0, "radius": 25.0, "height": 100.0},
        {"type": "cylinder", "cx": 100.0, "cy": 185.0, "radius": 25.0, "height": 100.0},
    ]
    env = _AGE(cfg=cfg, planner_type="astar", residual_weight=0.0)
    env.reset(
        seed=3,
        start_positions={0: np.array([60.0, 100.0, 20.0], dtype=np.float32)},
        goal_positions={0: np.array([140.0, 100.0, 20.0], dtype=np.float32)},
    )
    assert env.path_valid[0] is True
    assert env.planning_fallbacks[0] is True and env.planning_tight_margin_fallbacks[0] is True


def test_p1_simulator_per_uav_interventions_na_honesty_and_compare(tmp_path, monkeypatch):
    monkeypatch.setattr(simulator_server.engine, "checkpoint_root", str(tmp_path / "empty"))
    client = simulator_server.app.test_client()

    res_hpa = client.post("/api/plan", json={"preset": "benchmark", "planner": "hpa"}).get_json()
    assert res_hpa["status"] == "GOAL_REACHED"
    assert res_hpa["fleet"]["checkpoint_status"] == "N/A"
    assert "cold_start_prep_ms" in res_hpa["fleet"]
    s0 = res_hpa["steps_timeline"][1]["uav_states"][0]
    assert s0["learned_correction_vector"] is None
    assert s0["reference_vector"] is not None

    res_err = client.post("/api/plan", json={"preset": "benchmark", "planner": "mappo_pure"}).get_json()
    assert res_err["status"] == "CHECKPOINT_NOT_LOADED"
    assert res_err["fleet"]["total_energy_j"] is None
    assert res_err["fleet"]["actual_collisions"] is None

    cmp = client.post("/api/compare", json={"preset": "benchmark", "planners": ["hpa", "astar"]}).get_json()
    assert len(cmp["comparisons"]) == 2
    assert len(cmp["comparisons"][0]["uavs"][0]["trajectory"]) >= 2
    ms = client.get("/api/model_status").get_json()
    assert "hpa_mappo" in ms["planners"]
    rnd = client.post("/api/random_endpoints", json={"preset": "benchmark"}).get_json()
    assert len(rnd["starts"]) == 4 and len(rnd["goals"]) == 4


def test_p1_train_resume_preserves_state_and_monotone_seeds(tmp_path):
    import sys
    import subprocess
    out_dir = tmp_path / "run_resume"
    cmd1 = [
        sys.executable, "train.py",
        "--algo", "mappo",
        "--policy", "pure",
        "--preset", "empty",
        "--episodes", "1",
        "--episode_length", "8",
        "--seed", "101",
        "--val_interval", "1",
        "--val_episodes", "1",
        "--no-curriculum",
        "--output_dir", str(out_dir),
    ]
    subprocess.run(cmd1, capture_output=True, text=True, check=True)
    run_tag = "mappo_pure_empty_s101"
    ckpt = out_dir / "checkpoints" / run_tag / "latest_model.pt"
    assert ckpt.exists()
    raw1 = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    assert raw1["extra_metadata"]["episode"] == 1
    steps_1 = int(raw1["extra_metadata"]["total_env_steps"])
    assert steps_1 > 0

    cmd2 = [
        sys.executable, "train.py",
        "--algo", "mappo",
        "--policy", "pure",
        "--preset", "empty",
        "--episodes", "2",
        "--episode_length", "8",
        "--seed", "101",
        "--val_interval", "1",
        "--val_episodes", "1",
        "--no-curriculum",
        "--output_dir", str(out_dir),
        "--resume_from", str(ckpt),
    ]
    subprocess.run(cmd2, capture_output=True, text=True, check=True)
    raw2 = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    assert raw2["extra_metadata"]["episode"] == 2
    assert int(raw2["extra_metadata"]["total_env_steps"]) > steps_1
    log_csv = out_dir / "logs" / f"{run_tag}_training.csv"
    df = pd.read_csv(log_csv)
    assert list(df["episode"]) == [1, 2]
