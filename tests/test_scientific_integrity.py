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
