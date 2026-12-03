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
            if sr["method"] == "astar_orca":
                assert float(sr["acceleration_limit_violations_mean"]) == 0.0
            ep_sub = [r for r in ep_rows if r["method"] == sr["method"]]
            assert all(int(r["acceleration_limit_violations"]) <= int(r["emergency_braking_events"]) for r in ep_sub)
            assert all(r["interaction_difficulty"] in ("low", "medium", "high") for r in ep_sub)

        with open(traj_csv, "r", encoding="utf-8") as f:
            t_cols = set(csv.DictReader(f).fieldnames or [])
        assert {"vx", "vy", "vz", "speed", "min_peer_dist_m", "step_interventions"}.issubset(t_cols)


def test_evaluate_residual_ablations_and_manifest(tmp_path):
    for res_mode in ("zero", "random", "untrained"):
        out_dir = str(tmp_path / res_mode)
        args = parse_args([
            "--methods", "hpa_mappo",
            "--residual_mode", res_mode,
            "--preset", "benchmark",
            "--num_episodes", "1",
            "--episode_length", "50",
            "--allow_infeasible_episodes",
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


def test_na_global_planning_timing_and_n8_scalability(tmp_path):
    args = parse_args([
        "--methods", "hpa", "sapf", "rrt_star",
        "--preset", "benchmark",
        "--scenario_mode", "diverse",
        "--num_episodes", "2",
        "--episode_length", "40",
        "--num_uavs", "8",
        "--allow_infeasible_episodes",
        "--output_dir", str(tmp_path),
        "--device", "cpu",
    ])
    ep_csv, sum_csv, _ = run_benchmark(args)
    with open(ep_csv, "r", encoding="utf-8") as f:
        ep_rows = list(csv.DictReader(f))
    assert len(ep_rows) == 6
    modes_seen = {r["scenario_mode"] for r in ep_rows}
    assert len(modes_seen) >= 2 and all(int(r["num_uavs"]) == 8 for r in ep_rows)

    sapf_rows = [r for r in ep_rows if r["method"] == "sapf"]
    rrt_rows = [r for r in ep_rows if r["method"] == "rrt_star"]
    hpa_rows = [r for r in ep_rows if r["method"] == "hpa"]
    assert all(r["global_planning_time_ms"] == "" and r["cold_start_prep_ms"] == "" for r in sapf_rows)
    assert all(r["cold_start_prep_ms"] == "" and float(r["cached_query_time_ms"]) > 0.0 for r in rrt_rows)
    assert all(float(r["global_planning_time_ms"]) > 0.0 and float(r["safety_filter_time_ms"]) >= 0.0 for r in hpa_rows)
    assert all(float(r["fleet_control_step_time_ms"]) >= float(r["local_inference_time_ms"]) for r in ep_rows)


def test_planning_scalability_and_category_plots(tmp_path):
    from generate_publication_plots import generate_all
    from run_navigation_experiments import run_hpa_mappo_ablation, run_planning_scalability, run_uav_count_scalability, parse_args as exp_parse_args

    out_dir = str(tmp_path / "suite")
    b_args = parse_args([
        "--methods", "astar", "hpa", "astar_orca", "sapf",
        "--preset", "benchmark",
        "--scenario_mode", "diverse",
        "--num_episodes", "2",
        "--episode_length", "45",
        "--allow_infeasible_episodes",
        "--output_dir", out_dir,
        "--device", "cpu",
    ])
    run_benchmark(b_args)
    run_planning_scalability(out_dir, n_routes=1)
    exp_args = exp_parse_args([
        "--output_dir", out_dir,
        "--methods", "hpa", "astar_orca",
        "--num_episodes", "2",
        "--episode_length", "40",
        "--allow_infeasible_episodes",
        "--ablation_scenario_mode", "crossing",
    ])
    run_uav_count_scalability(exp_args, uav_counts=(4, 8), methods=("hpa", "astar_orca"), num_episodes=1)
    run_hpa_mappo_ablation(exp_args)
    figs = generate_all(out_dir, save_pdf=False)
    basenames = {os.path.basename(p) for p in figs}
    assert {
        "arrival_and_fleet_success.png",
        "cold_start_vs_cached_planning.png",
        "local_decision_latency.png",
        "min_inter_uav_separation.png",
        "planning_latency_vs_distance.png",
        "planning_latency_vs_map_size.png",
        "planning_latency_vs_density.png",
        "fleet_planning_time_vs_uav_count.png",
        "hpa_mappo_ablation.png",
    }.issubset(basenames)

    primary_dir = os.path.join(out_dir, "figures", "primary")
    traj_dir = os.path.join(out_dir, "figures", "trajectories")
    archive_dir = os.path.join(out_dir, "figures", "archive")
    primary_pngs = sorted(f for f in os.listdir(primary_dir) if f.endswith(".png"))
    assert len(primary_pngs) <= 8
    assert {
        "01_planning_latency_vs_distance.png",
        "02_planning_scalability_vs_map_size.png",
        "03_fleet_planning_time_vs_uav_count.png",
        "04_fleet_success_vs_uav_count.png",
        "05_mission_completion_time.png",
        "06_energy_consumption.png",
        "07_safety_interventions.png",
        "08_hpa_mappo_ablation.png",
    }.issubset(set(primary_pngs))
    assert os.path.exists(os.path.join(traj_dir, "trajectories_3d_hpa.png"))
    assert os.path.exists(os.path.join(traj_dir, "cooperative_interaction_timelines.png"))
    assert os.path.exists(os.path.join(archive_dir, "cold_start_vs_cached_planning.png"))


def test_multi_seed_checkpoint_aggregation(tmp_path):
    from models.mappo import MAPPOAgent

    ck_dir = tmp_path / "ckpts"
    ck_dir.mkdir()
    ckpts = []
    for seed_idx, seed_val in enumerate((42, 101)):
        ag = MAPPOAgent(
            obs_dim=72,
            state_dim=197,
            num_uavs=4,
            hidden_dim=64,
            critic_hidden_dim=64,
            policy_variant="hpa_residual",
            planner_type="hpa",
            has_path_context=True,
            action_scale=0.35,
            bounded_gaussian=True,
            use_layer_norm=True,
            device="cpu",
        )
        ck_path = str(ck_dir / f"hpa_s{seed_val}.pt")
        ag.save_checkpoint(
            ck_path,
            extra_metadata={"train_seed": seed_val, "train_env_steps": 1000 + seed_idx * 100},
        )
        ckpts.append(ck_path)

    out_dir = str(tmp_path / "ms_eval")
    args = parse_args([
        "--methods", "hpa_mappo",
        "--preset", "benchmark",
        "--scenario_mode", "diverse",
        "--num_episodes", "2",
        "--episode_length", "25",
        "--allow_infeasible_episodes",
        "--output_dir", out_dir,
        "--device", "cpu",
        "--ckpt_hpa_mappo", ckpts[0], ckpts[1],
    ])
    ep_csv, sum_csv, _ = run_benchmark(args)
    with open(ep_csv, "r", encoding="utf-8") as f:
        ep_rows = list(csv.DictReader(f))
    with open(sum_csv, "r", encoding="utf-8") as f:
        sum_rows = list(csv.DictReader(f))
    with open(os.path.join(out_dir, "benchmarks", "benchmark_manifest.json"), "r", encoding="utf-8") as mf:
        man = json.load(mf)

    assert len(ep_rows) == 4
    assert len({r["checkpoint_sha256"] for r in ep_rows}) == 2
    assert len(sum_rows) == 1 and int(sum_rows[0]["n_episodes"]) == 4
    assert sum_rows[0]["stat_aggregation_mode"] == "seed_clustered_t"
    assert int(sum_rows[0]["n_seed_clusters"]) == 2
    assert int(man["method_provenance"]["hpa_mappo"]["n_trained_seeds"]) == 2


def test_nominal_spatiotemporal_interaction_difficulty_classifier():
    from config import get_preset_config
    from env import MultiUAVEnv

    env = MultiUAVEnv(get_preset_config("benchmark"))
    env.reset(seed=7, scenario_mode="default")
    low_diff = env.assess_nominal_interaction_difficulty()
    assert low_diff["interaction_difficulty"] == "low"
    assert low_diff["predicted_conflicting_pairs"] == 0

    for mode in ("crossing", "swap", "merging", "bottleneck"):
        env.reset(seed=7, scenario_mode=mode)
        hi_diff = env.assess_nominal_interaction_difficulty()
        assert hi_diff["interaction_difficulty"] in ("medium", "high"), f"{mode}: {hi_diff}"
        assert hi_diff["predicted_conflicting_pairs"] >= 1
        assert hi_diff["predicted_min_inter_uav_dist_m"] < 12.0


def test_spatiotemporal_strictness_no_straight_fallback_no_100m_and_completion_time():
    import numpy as np
    import pytest
    from config import get_preset_config
    from env import MultiUAVEnv
    from env.safety_filter import SafetyFilter

    # 1. Single-UAV / undefined separation MUST return None, never artificial 100.0
    cfg1 = get_preset_config("empty", num_uavs=1)
    cfg1.perception.allow_single_uav_diagnostic = True
    e1 = MultiUAVEnv(cfg1)
    e1.reset(seed=1, scenario_mode="obstacle_free")
    d1 = e1.assess_nominal_interaction_difficulty()
    assert d1["predicted_min_inter_uav_dist_m"] is None
    assert d1["predicted_spatial_min_dist_m"] is None
    sf1 = SafetyFilter(obstacles=[])
    st1 = sf1.verify_final_positions(
        {0: np.array([50.0, 50.0, 30.0], dtype=np.float32)},
        {0: np.array([50.0, 50.0, 30.0], dtype=np.float32)},
    )
    assert st1["min_inter_uav_separation"] is None

    # 2. Failed planning (blocked enclave) MUST fail closed instead of straight-line fallback
    cfg = get_preset_config("empty", num_uavs=2)
    # Build sealed 3D cage centered at (150, 100) cleanly outside goals [150, 100] and [150, 106]
    ring_obs = [
        (124.0, 100.0, 10.0, 99.0),
        (176.0, 100.0, 10.0, 99.0),
        (150.0, 74.0, 10.0, 99.0),
        (150.0, 126.0, 10.0, 99.0),
        (132.0, 82.0, 10.0, 99.0),
        (132.0, 118.0, 10.0, 99.0),
        (168.0, 82.0, 10.0, 99.0),
        (168.0, 118.0, 10.0, 99.0),
    ]
    e_blk = MultiUAVEnv(cfg)
    s_fix = {
        0: np.array([40.0, 100.0, 50.0], dtype=np.float32),
        1: np.array([40.0, 90.0, 50.0], dtype=np.float32),
    }
    g_fix = {
        0: np.array([150.0, 100.0, 50.0], dtype=np.float32),
        1: np.array([150.0, 106.0, 50.0], dtype=np.float32),
    }
    e_blk.reset(seed=2, start_positions=s_fix, goal_positions=g_fix, obstacles=ring_obs)
    # Fixed endpoints MUST stay byte-for-byte immutable
    assert np.allclose(e_blk.positions[0], s_fix[0], atol=1e-6)
    assert np.allclose(e_blk.stations[0], g_fix[0], atol=1e-6)
    d_fail = e_blk.assess_nominal_interaction_difficulty(use_hpa=False, max_expansions=1500)
    assert d_fail["nominal_paths_valid"] is False
    assert d_fail["interaction_difficulty"] == "invalid"
    assert d_fail["predicted_min_inter_uav_dist_m"] is None

    # 3. Fleet completion timestamp MUST reflect actual re-stabilized station capture, NOT stale first_arrival
    cfg_fc = get_preset_config("empty", num_uavs=2)
    cfg_fc.physics.stop_on_arrival = False
    e_fc = MultiUAVEnv(cfg_fc)
    e_fc.reset(
        seed=3,
        scenario_mode="obstacle_free",
        start_positions={
            0: np.array([40.0, 100.0, 50.0], dtype=np.float32),
            1: np.array([40.0, 120.0, 50.0], dtype=np.float32),
        },
        goal_positions={
            0: np.array([41.0, 100.0, 50.0], dtype=np.float32),
            1: np.array([41.0, 120.0, 50.0], dtype=np.float32),
        },
    )
    # Step 1: both enter goal tolerance at t=0.5s
    e_fc.step({0: np.array([1.0, 0.0, 0.0]), 1: np.array([1.0, 0.0, 0.0])})
    # Step 2..6: UAV 0 leaves goal completely (stop_on_arrival=False), UAV 1 holds near goal
    for _ in range(5):
        _, _, _, _, inf_out = e_fc.step({0: np.array([1.0, 0.0, 0.0]), 1: np.zeros(3)})
    assert e_fc.first_arrival_steps[0] == 1
    assert e_fc.arrived_flags[0] is False
    assert inf_out["fleet_completion_time_s"] is None

    # 4. Isolated time vs altitude crossing distinction on MultiUAVEnv
    e_cross = MultiUAVEnv(get_preset_config("empty", num_uavs=2))
    e_cross.reset(
        seed=4,
        start_positions={
            0: np.array([50.0, 100.0, 50.0], dtype=np.float32),
            1: np.array([100.0, 50.0, 50.0], dtype=np.float32),
        },
        goal_positions={
            0: np.array([150.0, 100.0, 50.0], dtype=np.float32),
            1: np.array([100.0, 150.0, 50.0], dtype=np.float32),
        },
    )
    d_sim = e_cross.assess_nominal_interaction_difficulty()
    assert d_sim["predicted_conflicting_pairs"] == 1
    assert d_sim["interaction_difficulty"] in ("medium", "high")

    e_cross.reset(
        seed=5,
        start_positions={
            0: np.array([50.0, 100.0, 50.0], dtype=np.float32),
            1: np.array([100.0, 50.0, 60.0], dtype=np.float32),
        },
        goal_positions={
            0: np.array([150.0, 100.0, 50.0], dtype=np.float32),
            1: np.array([100.0, 150.0, 60.0], dtype=np.float32),
        },
    )
    d_alt = e_cross.assess_nominal_interaction_difficulty()
    assert d_alt["predicted_conflicting_pairs"] == 0
    assert d_alt["interaction_difficulty"] == "low"

    e_cross.reset(
        seed=6,
        start_positions={
            0: np.array([50.0, 100.0, 50.0], dtype=np.float32),
            1: np.array([100.0, 25.0, 50.0], dtype=np.float32),
        },
        goal_positions={
            0: np.array([150.0, 100.0, 50.0], dtype=np.float32),
            1: np.array([100.0, 150.0, 50.0], dtype=np.float32),
        },
    )
    d_lag = e_cross.assess_nominal_interaction_difficulty()
    assert d_lag["predicted_conflicting_pairs"] == 0
    assert d_lag["interaction_difficulty"] == "low"


def test_pre_training_physics_validation_cache_and_budget_invariants(tmp_path):
    """Verifies predictive braking kinematics, strict endpoint margins, horizon scoping, HPA isolation, and train budget=0."""
    from config import get_preset_config
    from env.multi_uav_env import MultiUAVEnv
    from models.astar import AStar3DPlanner
    from models.hpa import HierarchicalAStar
    from simulator.flight_engine import FlightEngine
    from train import parse_args as parse_train_args, train

    # 1. Predictive braking prevents crossing acceleration spikes while logging honest interventions
    eng = FlightEngine()
    cross_res = eng.simulate_mission({
        "preset": "benchmark",
        "scenario_mode": "crossing",
        "seed": 42,
        "num_uavs": 4,
        "planner": "hpa",
    })
    assert cross_res["fleet"]["physical_collisions"] == 0
    assert cross_res["fleet"]["acceleration_limit_violations"] == 0
    assert cross_res["fleet"]["max_executed_accel_mps2"] <= 2.0 + 1e-3
    assert cross_res["fleet"]["safety_interventions"] > 0

    # 2. Explicit start/goal endpoints enforce obstacle_margin and pairwise d_safe when safety filter is enabled
    cfg_obs = get_preset_config("empty", num_uavs=2)
    cfg_obs.physics.enable_safety_filter = True
    e_obs = MultiUAVEnv(cfg_obs)
    obs = [(100.0, 100.0, 10.0, 100.0)]
    with pytest.raises(AssertionError):
        e_obs.reset(
            seed=1,
            obstacles=obs,
            start_positions={
                0: np.array([111.0, 100.0, 50.0], dtype=np.float32),  # 1.0m clearance < obstacle_margin=2.0m
                1: np.array([40.0, 100.0, 50.0], dtype=np.float32),
            },
            goal_positions={
                0: np.array([160.0, 100.0, 50.0], dtype=np.float32),
                1: np.array([160.0, 130.0, 50.0], dtype=np.float32),
            },
        )
    with pytest.raises(AssertionError):
        e_obs.reset(
            seed=1,
            obstacles=[],
            start_positions={
                0: np.array([40.0, 100.0, 50.0], dtype=np.float32),
                1: np.array([42.0, 100.0, 50.0], dtype=np.float32),  # 2.0m < d_safe=5.0m
            },
            goal_positions={
                0: np.array([160.0, 100.0, 50.0], dtype=np.float32),
                1: np.array([160.0, 130.0, 50.0], dtype=np.float32),
            },
        )

    # 3. Horizon-faithful nominal conflict measurement never evaluates beyond episode_length
    cfg_short = get_preset_config("empty", num_uavs=2)
    cfg_short.mappo.episode_length = 10  # max single-UAV travel at dt=0.5, a_max=2.0, v_max=5.0 is 20m < 50m to center
    e_short = MultiUAVEnv(cfg_short)
    e_short.reset(
        seed=4,
        start_positions={
            0: np.array([50.0, 100.0, 50.0], dtype=np.float32),
            1: np.array([100.0, 50.0, 50.0], dtype=np.float32),
        },
        goal_positions={
            0: np.array([150.0, 100.0, 50.0], dtype=np.float32),
            1: np.array([100.0, 150.0, 50.0], dtype=np.float32),
        },
    )
    nom_short = e_short.simulate_nominal_kinematic_trajectories(use_hpa=False)
    assert len(nom_short["trajs"][0]) == 11
    diff_short = e_short.assess_nominal_interaction_difficulty(use_hpa=False)
    assert diff_short["predicted_conflicting_pairs"] == 0

    # 4. Scenario validation leaves HPA*/A* caches cold so cold-start timings remain uncontaminated
    HierarchicalAStar.clear_cache(clear_disk=False)
    AStar3DPlanner.clear_grid_cache()
    e_iso = MultiUAVEnv(get_preset_config("benchmark", num_uavs=4))
    e_iso._VERIFIED_MISSION_CACHE.clear()
    e_iso.reset(seed=777, scenario_mode="crossing")
    assert len(HierarchicalAStar._STATIC_GRAPH_CACHE) == 0
    assert len(AStar3DPlanner._STATIC_GRID_CACHE) == 0
    hpa_cold = HierarchicalAStar(
        obstacles=e_iso.active_obstacles,
        bounds=e_iso.bounds,
        enable_disk_cache=False,
    )
    assert hpa_cold.cache_source == "miss"
    assert hpa_cold.cold_start_prep_ms > 0.0

    # 5. train.py --total_env_steps 0 treats 0 as unlimited steps and runs exact --episodes
    t_args = parse_train_args([
        "--algo", "mappo",
        "--policy", "pure",
        "--preset", "empty",
        "--episodes", "2",
        "--episode_length", "12",
        "--total_env_steps", "0",
        "--no-curriculum",
        "--scenario_mode", "obstacle_free",
        "--val_episodes", "1",
        "--val_interval", "0",
        "--checkpoint_interval", "2",
        "--output_dir", str(tmp_path / "t0"),
        "--device", "cpu",
    ])
    res_t0 = train(t_args)
    with open(res_t0["manifest_path"], "r", encoding="utf-8") as mf0:
        man_t0 = json.load(mf0)
    assert man_t0["completed_episodes"] == 2
    assert man_t0["budget_mode"] == "completed_episodes"

    # 6. benchmark_summary.csv exposes train_episodes provenance column cleanly
    _, sum_csv_t, _ = run_benchmark(parse_args([
        "--methods", "hpa",
        "--preset", "benchmark",
        "--num_episodes", "1",
        "--episode_length", "30",
        "--allow_infeasible_episodes",
        "--output_dir", str(tmp_path / "eval_p"),
        "--device", "cpu",
    ]))
    with open(sum_csv_t, "r", encoding="utf-8") as sf:
        sum_cols = set(csv.DictReader(sf).fieldnames or [])
    assert "train_episodes" in sum_cols


def test_evaluator_scientific_integrity_fixes(tmp_path):
    from config import get_preset_config
    from env import AStarGuidedEnv, MultiUAVEnv
    from evaluate import generate_scenario_manifest
    from models import HPABaseline, MAPPOAgent

    # 1. Strict feasibility rejects infeasible short-horizon crossing missions by default
    inf_args = parse_args([
        "--methods", "hpa",
        "--preset", "benchmark",
        "--scenario_mode", "crossing",
        "--num_episodes", "1",
        "--episode_length", "25",
    ])
    with pytest.raises(RuntimeError, match="Failed to generate a feasible evaluation mission"):
        generate_scenario_manifest(inf_args)

    # 2. Loaded scenario manifest is revalidated against evaluation bounds/physics
    good_args = parse_args([
        "--methods", "hpa",
        "--preset", "benchmark",
        "--scenario_mode", "crossing",
        "--num_episodes", "1",
        "--episode_length", "140",
    ])
    eps = generate_scenario_manifest(good_args)
    assert eps[0]["feasibility_verified"] is True
    assert float(eps[0]["nominal_feasible_path_length_m"]) > 0.0

    bad_man = tmp_path / "bad_manifest.json"
    bad_ep = dict(eps[0])
    bad_ep["d_safe"] = 99.0
    bad_man.write_text(json.dumps({"episodes": [bad_ep]}), encoding="utf-8")
    with pytest.raises(ValueError, match="parameter mismatch"):
        generate_scenario_manifest(parse_args([
            "--preset", "benchmark",
            "--scenario_manifest", str(bad_man),
            "--episode_length", "140",
        ]))

    # 3. HPABaseline and AStarGuidedEnv produce bit-identical initial reference paths on identical missions
    for sc_mode in ("crossing", "opposing", "canyon"):
        use_preset = "canyon" if sc_mode == "canyon" else "benchmark"
        mode_name = "obstacle_constrained" if sc_mode == "canyon" else sc_mode
        cfg = get_preset_config(use_preset, num_uavs=4)
        e_base = MultiUAVEnv(cfg, has_path_context=False, build_state=False)
        e_base.reset(seed=42, scenario_mode=mode_name)
        starts = {j: e_base.positions[j].copy() for j in range(4)}
        goals = {j: e_base.stations[j].copy() for j in range(4)}
        obs_list = list(e_base.active_obstacles)

        hpa_cls = HPABaseline(e_base, grid_res=cfg.planner.voxel_resolution, region_size=cfg.planner.region_size, defer_initial_plan=True)
        hpa_cls.reset()

        e_guided = AStarGuidedEnv(cfg=cfg, planner_type="hpa", residual_weight=0.0, build_state=False, defer_initial_plan=True)
        e_guided.reset(seed=42, scenario_mode=mode_name, start_positions=starts, goal_positions=goals, obstacles=obs_list)

        for j in range(4):
            p_cls = [np.round(p, 5).tolist() for p in hpa_cls.global_paths[j]]
            p_gui = [np.round(p, 5).tolist() for p in e_guided.global_paths[j]]
            assert p_cls == p_gui and len(p_cls) >= 2

    # 4. Cross-method cache isolation (`isolated_amortized` starts cold for BOTH hpa & hpa_mappo; `warm` hits RAM for BOTH)
    iso_dir = tmp_path / "iso_cache"
    ep_csv_iso, sum_csv_iso, _ = run_benchmark(parse_args([
        "--methods", "hpa", "hpa_mappo",
        "--residual_mode", "zero",
        "--preset", "benchmark",
        "--scenario_mode", "crossing",
        "--num_episodes", "2",
        "--episode_length", "120",
        "--cache_mode", "isolated_amortized",
        "--output_dir", str(iso_dir),
        "--device", "cpu",
    ]))
    with open(ep_csv_iso, "r", encoding="utf-8") as f:
        iso_rows = list(csv.DictReader(f))
    ep0_hpa = [r for r in iso_rows if r["method"] == "hpa"][0]
    ep0_hm = [r for r in iso_rows if r["method"] == "hpa_mappo"][0]
    assert ep0_hpa["cache_source"] == "miss" and ep0_hm["cache_source"] == "miss"
    assert all(float(r["fleet_control_step_time_ms"]) >= float(r["decision_plus_sf_time_ms"]) for r in iso_rows)
    assert all(float(r["strict_fleet_success_pct"]) <= float(r["collision_free_fleet_success_pct"]) for r in iso_rows)
    assert all(0.0 <= float(r["sw_straight_efficiency"]) <= float(r["spl"]) + 1e-4 for r in iso_rows)
    assert all(float(r["spl"]) <= 1.0 + 1e-4 for r in iso_rows)

    warm_dir = tmp_path / "warm_cache"
    ep_csv_w, _, _ = run_benchmark(parse_args([
        "--methods", "hpa", "hpa_mappo",
        "--residual_mode", "zero",
        "--preset", "benchmark",
        "--scenario_mode", "crossing",
        "--num_episodes", "1",
        "--episode_length", "120",
        "--cache_mode", "warm",
        "--output_dir", str(warm_dir),
        "--device", "cpu",
    ]))
    with open(ep_csv_w, "r", encoding="utf-8") as f:
        w_rows = list(csv.DictReader(f))
    assert all(r["cache_source"] == "ram" for r in w_rows)

    cold_dir = tmp_path / "cold_cache"
    ep_csv_c, sum_csv_c, _ = run_benchmark(parse_args([
        "--methods", "hpa", "hpa_mappo",
        "--residual_mode", "zero",
        "--preset", "benchmark",
        "--scenario_mode", "crossing",
        "--num_episodes", "2",
        "--episode_length", "120",
        "--cache_mode", "cold",
        "--output_dir", str(cold_dir),
        "--device", "cpu",
    ]))
    with open(ep_csv_c, "r", encoding="utf-8") as f:
        c_rows = list(csv.DictReader(f))
    with open(os.path.join(str(cold_dir), "benchmarks", "benchmark_manifest.json"), "r", encoding="utf-8") as mf:
        c_man = json.load(mf)
    assert all(r["cache_source"] == "miss" for r in c_rows)
    assert int(c_man["method_provenance"]["hpa"]["n_trained_seeds"]) == 0
    assert int(c_man["method_provenance"]["hpa_mappo"]["n_trained_seeds"]) == 0
    assert c_man["all_missions_feasible"] is True

    # 5. `--publication_strict` rejects untrained/smoke/duplicate checkpoints & seed CI uses cluster count
    smoke_ck = tmp_path / "smoke_bad.pt"
    ag = MAPPOAgent(
        obs_dim=72, state_dim=197, num_uavs=4, hidden_dim=32, critic_hidden_dim=32,
        policy_variant="hpa_residual", planner_type="hpa", has_path_context=True,
        action_scale=0.35, bounded_gaussian=True, use_layer_norm=True, device="cpu",
    )
    ag.save_checkpoint(str(smoke_ck), extra_metadata={"episode": 10, "train_seed": 42})
    with pytest.raises(ValueError, match="publication_strict"):
        run_benchmark(parse_args([
            "--methods", "hpa_mappo",
            "--publication_strict",
            "--ckpt_hpa_mappo", str(smoke_ck),
            "--output_dir", str(tmp_path / "pub_fail"),
        ]))
    with pytest.raises(ValueError, match="Duplicate checkpoint hash"):
        run_benchmark(parse_args([
            "--methods", "hpa_mappo",
            "--ckpt_hpa_mappo", str(smoke_ck), str(smoke_ck),
            "--output_dir", str(tmp_path / "dup_fail"),
        ]))



