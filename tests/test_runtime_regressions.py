"""Runtime Regression Tests: Training CLI Smoke, Parallel VecEnv, Manifest & Physics Parity."""

import json
import os
import tempfile
import numpy as np

from config import get_preset_config
from env import AStarGuidedEnv, make_vec_env
from main import main
from models import AStarBaseline, MAPPOAgent
from train import parse_args, train


def test_short_training_smoke_pure_and_hpa_residual():
    with tempfile.TemporaryDirectory() as td:
        out_pure = train(
            parse_args([
                "--algo", "mappo",
                "--policy", "pure",
                "--preset", "empty",
                "--num_uavs", "4",
                "--episodes", "3",
                "--episode_length", "20",
                "--rollout_episodes", "2",
                "--batch_size", "16",
                "--val_interval", "2",
                "--val_episodes", "2",
                "--no-curriculum",
                "--scenario_mode", "obstacle_free",
                "--output_dir", td,
                "--run_name", "reg_pure",
                "--device", "cpu",
            ])
        )
        assert os.path.exists(out_pure["csv_path"])
        assert os.path.exists(out_pure["best_checkpoint"])

        out_hpa = train(
            parse_args([
                "--algo", "mappo",
                "--policy", "hpa_residual",
                "--preset", "benchmark",
                "--num_uavs", "4",
                "--episodes", "2",
                "--episode_length", "20",
                "--rollout_episodes", "2",
                "--batch_size", "16",
                "--val_interval", "2",
                "--val_episodes", "2",
                "--output_dir", td,
                "--run_name", "reg_hpa",
                "--device", "cpu",
            ])
        )
        assert os.path.exists(out_hpa["csv_path"])
        assert os.path.exists(out_hpa["best_checkpoint"])


def test_parallel_vec_env_sync_and_subproc_with_gae_and_budget(tmp_path):
    # Verify matched_fixed curriculum + total_env_steps + sync E=2 + matched_team + manifest
    out_sync = train(
        parse_args([
            "--algo", "mappo",
            "--policy", "pure",
            "--preset", "benchmark",
            "--num_envs", "2",
            "--vec_backend", "sync",
            "--rollout_steps", "20",
            "--total_env_steps", "80",
            "--episode_length", "20",
            "--batch_size", "16",
            "--val_interval", "1",
            "--val_episodes", "2",
            "--reward_sharing", "matched_team",
            "--curriculum_schedule", "matched_fixed",
            "--output_dir", str(tmp_path / "sync"),
            "--run_name", "vec_sync_test",
            "--device", "cpu",
        ])
    )
    assert out_sync["total_env_steps"] >= 80
    assert os.path.exists(out_sync["manifest_path"])
    with open(out_sync["manifest_path"], "r", encoding="utf-8") as mf:
        man = json.load(mf)
        assert man["best_checkpoint_sha256"] is not None
        assert sum(man["curriculum_stage_steps"].values()) == man["total_env_steps"]

    # Verify persistent Windows-safe SubprocVectorNavEnv
    cfg = get_preset_config("empty", num_uavs=4)
    cfg.mappo.episode_length = 12
    sub = make_vec_env(cfg, "pure", num_envs=2, backend="subproc", base_seed=11)
    try:
        obs_b, st_b = sub.reset()
        assert obs_b.shape == (2, 4, 57) and st_b.shape == (2, 137)
        agent = MAPPOAgent(sub.obs_dim, sub.state_dim, num_uavs=4, policy_variant="pure", device="cpu")
        for _ in range(4):
            ab, lpb = agent.select_actions_batch(obs_b)
            vb = agent.get_values_batch(st_b)
            nob, nsb, rb, db, tb, _, mb, _, _ = sub.step(ab)
            agent.buffer.add_batch(obs_b, st_b, ab, lpb, rb, db, vb, tb, np.zeros(2, dtype=np.float32), active_mask_arr=mb)
            obs_b, st_b = nob, nsb
        agent.buffer.compute_returns_and_advantages(last_value=agent.get_values_batch(st_b))
        diag = agent.update()
        assert np.isfinite(diag["actor_loss"]) and np.isfinite(diag["critic_loss"])
    finally:
        sub.close()


def test_astar_guided_single_obs_matches_astar_baseline_with_zero_kinematic_violations():
    cfg_a = get_preset_config("benchmark", num_uavs=4)
    env_g = AStarGuidedEnv(cfg_a, planner_type="hpa", residual_weight=0.0, lightweight_telemetry=False)
    o_g, _ = env_g.reset(seed=7, scenario_mode="default")

    cfg_b = get_preset_config("benchmark", num_uavs=4)
    from env import MultiUAVEnv
    env_b = MultiUAVEnv(cfg_b, has_path_context=False)
    o_b, _ = env_b.reset(seed=7, scenario_mode="default")
    from models import HPABaseline
    base = HPABaseline(env_b)

    z = {j: np.zeros(3, dtype=np.float32) for j in range(4)}
    for _ in range(env_g.episode_length):
        _, _, _, d_g, inf_g = env_g.step(z)
        act_b = base.select_actions(o_b)
        o_b, _, _, d_b, inf_b = env_b.step(act_b)
        assert inf_g["kinematic_limits_verified"] is True
        assert inf_g["velocity_limit_violations"] == 0 and inf_g["acceleration_limit_violations"] == 0
        for j in range(4):
            assert np.allclose(env_g.positions[j], env_b.positions[j], atol=1e-5)
        if d_g or d_b:
            assert d_g == d_b
            break
