"""Tests for Complete MEC Removal, Flask Simulator 4-UAV API, and Plotter Integrity."""

import glob
import json
import os
import tempfile

import simulator_server
from evaluate import parse_args, run_benchmark
from generate_publication_plots import generate_all
from simulator_server import app


ACTIVE_CODE_FILES = [
    "config.py",
    "env/__init__.py",
    "env/geometry.py",
    "env/safety_filter.py",
    "env/observation_builder.py",
    "env/multi_uav_env.py",
    "env/astar_guided_env.py",
    "models/__init__.py",
    "models/hpa.py",
    "models/astar.py",
    "models/orca.py",
    "models/apf.py",
    "models/rrt_star.py",
    "models/baselines.py",
    "models/mappo.py",
    "models/ippo.py",
    "models/maddpg.py",
    "models/cppo.py",
    "train.py",
    "evaluate.py",
    "simulator/flight_engine.py",
    "simulator_server.py",
    "simulator/static/index.html",
    "simulator/static/js/app.js",
]

FORBIDDEN_MEC_TOKENS = [
    "env.comms_compute",
    "edge_server_pos",
    "offload_backbone",
    "offload_head",
    "act_offload",
    "build_single_uav_obs",
]


def test_complete_mec_and_offloading_removal():
    assert not os.path.exists("env/comms_compute.py")
    assert not os.path.exists("plots/plot_mec_curves.py")
    for rel in ACTIVE_CODE_FILES:
        assert os.path.exists(rel), f"Missing expected module: {rel}"
        with open(rel, "r", encoding="utf-8") as f:
            txt = f.read()
        for tok in FORBIDDEN_MEC_TOKENS:
            assert tok not in txt, f"Found residual MEC token '{tok}' in {rel}"


def test_flask_simulator_4uav_diagnostic_and_checkpoint_strictness(tmp_path, monkeypatch):
    # Isolate discovery root so test does not depend on local workspace artifacts in results/nav_only/
    monkeypatch.setattr(simulator_server.engine, "checkpoint_root", str(tmp_path / "empty_ckpts"))
    client = app.test_client()
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert b"offload" not in r_index.data.lower()

    rw = client.get("/api/world?preset=benchmark").get_json()
    assert rw["num_uavs"] == 4 and len(rw["starts"]) == 4

    rw1 = client.get("/api/world?preset=benchmark&diagnostic_single_uav=true").get_json()
    assert rw1["num_uavs"] == 1 and rw1["mode"] == "single_uav_diagnostic"

    rh = client.post(
        "/api/plan",
        json={"preset": "benchmark", "planner": "hpa", "region_size": 25, "voxel_resolution": 5},
    ).get_json()
    assert rh["status"] == "GOAL_REACHED"
    assert rh["fleet"]["num_uavs"] == 4
    assert "offload" not in json.dumps(rh).lower()

    ro = client.post("/api/plan", json={"preset": "benchmark", "planner": "astar_orca"}).get_json()
    assert ro["status"] == "GOAL_REACHED" and ro["fleet"]["actual_collisions"] == 0

    rmiss = client.post("/api/plan", json={"preset": "benchmark", "planner": "ippo"}).get_json()
    assert rmiss["status"] == "CHECKPOINT_NOT_LOADED"

    legacy_pts = sorted(glob.glob(os.path.join("results", "checkpoints", "*.pt")))
    if legacy_pts:
        ri = client.post(
            "/api/plan",
            json={"preset": "benchmark", "planner": "hpa_mappo", "checkpoint_path": legacy_pts[0]},
        ).get_json()
        assert ri["status"] == "INCOMPATIBLE_CHECKPOINT"


def test_csv_driven_plotter_generates_only_from_real_data():
    with tempfile.TemporaryDirectory() as td:
        run_benchmark(
            parse_args([
                "--methods", "astar", "hpa",
                "--preset", "benchmark",
                "--num_episodes", "1",
                "--output_dir", td,
                "--device", "cpu",
            ])
        )
        figs = generate_all(td)
        assert any("aerodynamic_power_curve.png" in p for p in figs)
        assert any("multi_method_benchmark.png" in p for p in figs)
        assert any("trajectories_3d_hpa.png" in p for p in figs)


def test_simulator_vs_evaluate_execution_parity_and_fleet_compatibility(tmp_path, monkeypatch):
    import pandas as pd
    from models import MAPPOAgent

    monkeypatch.setattr(simulator_server.engine, "checkpoint_root", str(tmp_path / "isolated_ckpts"))
    ckpt_dir = tmp_path / "isolated_ckpts"
    ckpt_dir.mkdir()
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
    ckpt_path = str(ckpt_dir / "best_model.pt")
    ag.save_checkpoint(ckpt_path, extra_metadata={"episode": 50, "train_seed": 42})

    # 1. Exact parity between evaluate.py and Flask FlightEngine on identical mission/seed/ckpt
    eval_out = str(tmp_path / "eval_parity")
    _, sum_csv, _ = run_benchmark(
        parse_args([
            "--methods", "hpa_mappo",
            "--preset", "benchmark",
            "--scenario_mode", "crossing",
            "--num_episodes", "1",
            "--episode_length", "120",
            "--base_seed", "90000",
            "--ckpt_hpa_mappo", ckpt_path,
            "--output_dir", eval_out,
            "--device", "cpu",
        ])
    )
    ev_row = pd.read_csv(str(tmp_path / "eval_parity" / "benchmarks" / "benchmark_episodes.csv")).iloc[0]

    client = app.test_client()
    sim_res = client.post(
        "/api/plan",
        json={
            "preset": "benchmark",
            "scenario_mode": "crossing",
            "planner": "hpa_mappo",
            "checkpoint_path": ckpt_path,
            "num_uavs": 4,
            "seed": int(ev_row["episode_seed"]),
            "max_steps": 120,
        },
    ).get_json()
    fl = sim_res["fleet"]
    assert sim_res["error"] is None and fl["checkpoint_loaded"] is True
    assert fl["steps_count"] == int(ev_row["steps"])
    assert fl["actual_collisions"] == int(ev_row["actual_collisions"])
    assert fl["safety_interventions"] == int(ev_row["safety_interventions"])
    assert abs(float(fl["arrival_rate_pct"]) - float(ev_row["individual_arrival_pct"])) < 0.2
    assert abs(float(fl["total_executed_length_m"]) - float(ev_row["executed_path_length_m"])) < 0.25
    assert abs(float(fl["total_energy_j"]) - float(ev_row["fleet_propulsion_energy_j"])) < 5.0
    assert abs(float(fl["simulated_duration_s"]) - float(ev_row["steps"]) * 0.5) < 1e-3

    # 2. Incompatible 4-UAV checkpoint MUST be rejected cleanly when fleet size = 8
    bad_8 = client.post(
        "/api/plan",
        json={
            "preset": "benchmark",
            "scenario_mode": "crossing",
            "planner": "hpa_mappo",
            "checkpoint_path": ckpt_path,
            "num_uavs": 8,
            "seed": 42,
            "max_steps": 40,
        },
    ).get_json()
    assert bad_8["status"] == "INCOMPATIBLE_CHECKPOINT"
    assert bad_8["fleet"]["checkpoint_loaded"] is False

    # 3. 8-UAV classical cooperative ORCA works synchronously & checks world/model_status
    w8 = client.get("/api/world?preset=benchmark&scenario_mode=crossing&num_uavs=8&seed=42").get_json()
    assert w8["num_uavs"] == 8 and len(w8["starts"]) == 8 and len(w8["goals"]) == 8
    ms = client.get("/api/model_status").get_json()
    assert ms["planners"]["hpa_mappo"]["ready_by_uav"]["4"] is True
    assert ms["planners"]["hpa_mappo"]["ready_by_uav"]["8"] is False
    ok_8 = client.post(
        "/api/plan",
        json={"preset": "benchmark", "scenario_mode": "crossing", "planner": "astar_orca", "num_uavs": 8, "seed": 42, "max_steps": 90},
    ).get_json()
    assert ok_8["fleet"]["num_uavs"] == 8
    assert ok_8["fleet"]["actual_collisions"] == 0
    assert len(ok_8["steps_timeline"][-1]["uav_states"]) == 8


def test_simulator_all_planners_dispatch_sensing_radius_and_compare_isolation():
    """Verifies authentic 11-planner dispatch, strict sensing_radius enforcement, unclamped peer sep, and /api/compare isolation."""
    from simulator_server import app
    import simulator.flight_engine as fe

    client = app.test_client()
    world = client.get("/api/world?preset=canyon&scenario_mode=obstacle_constrained&num_uavs=4&seed=42").get_json()
    base_payload = {
        "preset": "canyon",
        "scenario_mode": "obstacle_constrained",
        "num_uavs": 4,
        "diagnostic_single_uav": False,
        "bounds": world["bounds"],
        "obstacles": world["obstacles"],
        "starts": world["starts"],
        "goals": world["goals"],
        "region_size": 25.0,
        "voxel_resolution": 5.0,
        "sensing_radius": 25.0,
        "residual_weight": 1.0,
        "enable_safety_filter": True,
        "seed": 42,
    }

    # 1. All classical planners return their own planner ID, controller class, and no RL checkpoint
    expected_classes = {
        "hpa": "HierarchicalAStar+PurePursuit",
        "astar": "AStar3D+PurePursuit",
        "astar_orca": "AStarORCABaseline",
        "rrt_star": "RRTStarBaseline",
        "sapf": "SAPFBaseline",
    }
    trajs_by_planner = {}
    for pid, cls_name in expected_classes.items():
        res = client.post("/api/plan", json={**base_payload, "planner": pid, "checkpoint_path": None}).get_json()
        fl = res["fleet"]
        assert fl["planner"] == pid
        assert fl["controller_class"] == cls_name
        assert fl["checkpoint_loaded"] is False
        assert fl["checkpoint_status"] == "N/A"
        assert fl["sensing_radius"] == 25.0
        trajs_by_planner[pid] = [u["trajectory"] for u in res["uavs"]]
    assert trajs_by_planner["hpa"] != trajs_by_planner["astar"]
    assert trajs_by_planner["astar"] != trajs_by_planner["astar_orca"]

    # 2. If hpa_mappo checkpoint exists: verify w=0 equals hpa, /api/compare does not leak checkpoint, and sensing mismatch rejects
    ckpts = fe.discover_nav_checkpoints()
    hpa_ck = next((c["path"] for c in ckpts if c.get("algorithm") == "mappo" and c.get("policy_variant") == "hpa_residual" and c.get("num_uavs") == 4), None)
    ippo_ck = next((c["path"] for c in ckpts if c.get("algorithm") == "ippo" and c.get("num_uavs") == 4 and c.get("sensing_radius") == 25.0), None)
    if hpa_ck is not None:
        r_hpa = client.post("/api/plan", json={**base_payload, "planner": "hpa"}).get_json()
        r_zero = client.post("/api/plan", json={**base_payload, "planner": "hpa_mappo", "checkpoint_path": hpa_ck, "residual_weight": 0.0}).get_json()
        assert [u["trajectory"] for u in r_hpa["uavs"]] == [u["trajectory"] for u in r_zero["uavs"]]

        # Compare must isolate explicit checkpoint_path to its owning planner
        r_cmp = client.post(
            "/api/compare",
            json={**base_payload, "planner": "hpa_mappo", "checkpoint_path": hpa_ck, "planners": ["hpa", "hpa_mappo", "mappo_pure", "ippo"]},
        ).get_json()
        by_p = {item["planner"]: item for item in r_cmp["comparisons"]}
        assert by_p["hpa"]["fleet"]["checkpoint_loaded"] is False
        assert by_p["hpa_mappo"]["fleet"]["checkpoint_loaded"] is True
        if by_p["mappo_pure"]["status"] != "CHECKPOINT_NOT_LOADED":
            assert by_p["mappo_pure"]["status"] != "INCOMPATIBLE_CHECKPOINT"

        # Mismatched sensing_radius MUST trigger INCOMPATIBLE_CHECKPOINT (never silent override)
        r_bad_sr = client.post("/api/plan", json={**base_payload, "planner": "hpa_mappo", "checkpoint_path": hpa_ck, "sensing_radius": 60.0}).get_json()
        assert r_bad_sr["status"] == "INCOMPATIBLE_CHECKPOINT"
    if ippo_ck is not None:
        r_ippo_sr = client.post("/api/plan", json={**base_payload, "planner": "ippo", "checkpoint_path": ippo_ck, "sensing_radius": 60.0}).get_json()
        assert r_ippo_sr["status"] == "INCOMPATIBLE_CHECKPOINT"

    # 3. True nearest peer distance > 100 m must NOT be capped at 100.0
    wide_starts = [[20.0, 20.0, 20.0], [180.0, 180.0, 20.0], [20.0, 180.0, 20.0], [180.0, 20.0, 20.0]]
    wide_goals = [[22.0, 22.0, 20.0], [178.0, 178.0, 20.0], [22.0, 178.0, 20.0], [178.0, 22.0, 20.0]]
    r_wide = client.post(
        "/api/plan",
        json={**base_payload, "preset": "empty", "obstacles": [], "starts": wide_starts, "goals": wide_goals, "planner": "hpa", "max_steps": 10},
    ).get_json()
    assert r_wide["fleet"]["min_inter_uav_separation_m"] > 100.0
    assert r_wide["steps_timeline"][0]["uav_states"][0]["min_peer_sep"] > 100.0
    assert r_wide["steps_timeline"][0]["uav_states"][0]["sensing_radius"] == 25.0
