"""Tests for Benchmark Evaluation Protocol, Strict Checkpoint Gating, and CSV Parity."""

import csv
import tempfile
import numpy as np
import pytest

from evaluate import parse_args, run_benchmark


def test_evaluate_rejects_missing_rl_checkpoints_by_default():
    with tempfile.TemporaryDirectory() as td:
        for method in ("mappo_pure", "ippo", "hpa_mappo"):
            args = parse_args(["--methods", method, "--num_episodes", "1", "--output_dir", td])
            with pytest.raises(FileNotFoundError):
                run_benchmark(args)


def test_benchmark_csv_metrics_recomputed_cleanly():
    with tempfile.TemporaryDirectory() as td:
        args = parse_args([
            "--methods", "astar", "hpa", "astar_orca",
            "--preset", "benchmark",
            "--num_episodes", "2",
            "--output_dir", td,
            "--device", "cpu",
        ])
        ep_csv, sum_csv, traj_csv = run_benchmark(args)

        with open(ep_csv, "r", encoding="utf-8") as f:
            ep_rows = list(csv.DictReader(f))
        with open(sum_csv, "r", encoding="utf-8") as f:
            sum_rows = list(csv.DictReader(f))
        with open(traj_csv, "r", encoding="utf-8") as f:
            traj_rows = list(csv.DictReader(f))

        assert len(ep_rows) == 6
        assert len(sum_rows) == 3
        assert len(traj_rows) > 0

        for sr in sum_rows:
            sub = [float(r["fleet_success_pct"]) for r in ep_rows if r["method"] == sr["method"]]
            assert abs(float(sr["fleet_success_pct_mean"]) - float(np.mean(sub))) < 1e-3
            assert float(sr["actual_collisions_mean"]) == 0.0
