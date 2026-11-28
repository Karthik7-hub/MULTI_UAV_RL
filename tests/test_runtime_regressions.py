"""Runtime Regression Tests: Training CLI Smoke & Main Dispatcher Verification."""

import os
import tempfile

from main import main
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
