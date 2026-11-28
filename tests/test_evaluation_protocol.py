"""Tests for Benchmark Evaluation Protocol, Strict Checkpoint Gating, and CSV Parity."""

import csv
import json
import os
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
            assert "spl_mean" in sr and "cold_start_prep_ms_mean" in sr and "graph_memory_kb_mean" in sr
            assert float(sr["velocity_limit_violations_mean"]) == 0.0
            assert float(sr["acceleration_limit_violations_mean"]) == 0.0


def test_evaluate_residual_ablations_and_manifest(tmp_path):
    for res_mode in ("zero", "random", "untrained"):
        out_dir = str(tmp_path / res_mode)
        args = parse_args([
            "--methods", "hpa_mappo",
            "--residual_mode", res_mode,
            "--preset", "benchmark",
            "--num_episodes", "1",
            "--episode_length", "50",
            "--output_dir", out_dir,
            "--device", "cpu",
        ])
        _, sum_csv, _ = run_benchmark(args)
        with open(sum_csv, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 1
        assert "succ_only_executed_path_length_m_mean" in rows[0]
        assert os.path.exists(os.path.join(out_dir, "benchmarks", "benchmark_manifest.json"))
        with open(os.path.join(out_dir, "benchmarks", "benchmark_manifest.json"), "r", encoding="utf-8") as mf:
            man = json.load(mf)
            assert man["schema_version"] == "nav_only_v1" and "test_seeds" in man
