"""Tests for AStarGuidedEnv Parity, Zero-Residual Identity, and Nonzero RL Causality."""

import numpy as np

from config import get_preset_config
from env import AStarGuidedEnv, MultiUAVEnv
from models import AStarBaseline, HPABaseline


def test_zero_residual_trajectory_equality_hpa_and_astar():
    for ptype in ("hpa", "astar"):
        c1 = get_preset_config("benchmark")
        c2 = get_preset_config("benchmark")
        e1 = MultiUAVEnv(c1)
        base = HPABaseline(e1) if ptype == "hpa" else AStarBaseline(e1, planner_type="astar")
        o1, _ = e1.reset(seed=7)
        base.reset()

        e2 = AStarGuidedEnv(c2, planner_type=ptype, residual_weight=0.0)
        e2.reset(seed=7)

        max_pos_diff = 0.0
        last_inf = {}
        for _ in range(160):
            o1, _, r1, d1, _ = e1.step(base.select_actions(o1))
            # Pass strong adversarial nonzero action; residual_weight=0.0 must ignore it completely
            _, _, r2, d2, last_inf = e2.step({j: np.array([1.0, -1.0, 0.8], dtype=np.float32) for j in range(4)})
            for j in range(4):
                max_pos_diff = max(max_pos_diff, float(np.max(np.abs(e1.positions[j] - e2.positions[j]))))
            assert abs(r1 - r2) < 1e-5
            if d1 or d2:
                assert d1 == d2
                break

        assert max_pos_diff < 1e-5, f"{ptype} zero-residual drift={max_pos_diff}"
        assert last_inf["fleet_mission_success"] is True


def test_nonzero_actor_residual_causality():
    cfg0 = get_preset_config("benchmark")
    cfg1 = get_preset_config("benchmark")
    e_zero = AStarGuidedEnv(cfg0, planner_type="hpa", residual_weight=0.0)
    e_res = AStarGuidedEnv(cfg1, planner_type="hpa", residual_weight=1.0, residual_max_ratio=0.35)
    e_zero.reset(seed=7)
    e_res.reset(seed=7)

    mock_act = {j: np.array([0.0, 0.0, 1.0], dtype=np.float32) for j in range(4)}
    for _ in range(4):
        _, _, _, _, i0 = e_zero.step(mock_act)
        _, _, _, _, i1 = e_res.step(mock_act)

    diffs = [float(np.linalg.norm(e_res.positions[j] - e_zero.positions[j])) for j in range(4)]
    assert all(d > 0.1 for d in diffs), f"Expected nonzero residual trajectory delta, got {diffs}"
    assert i1["effective_residual_weight"] == 1.0
    assert i0["effective_residual_weight"] == 0.0
