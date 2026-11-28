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
