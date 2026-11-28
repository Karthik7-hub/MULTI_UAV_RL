"""Tests for MAPPO, IPPO, MADDPG, CPPO Integrity, Per-Episode GAE, and Active Masking."""

import numpy as np
import torch

from config import get_preset_config
from env import MultiUAVEnv
from models import (
    CPPOAgent,
    IPPOAgent,
    IPPORolloutBuffer,
    MADDPGAgent,
    MAPPOAgent,
    RolloutBuffer,
)


def test_mappo_exact_raw_action_logprob_parity_and_diagnostics():
    cfg = get_preset_config("benchmark")
    env = MultiUAVEnv(cfg)
    agent = MAPPOAgent(
        obs_dim=env.obs_dim,
        state_dim=env.state_dim,
        num_uavs=4,
        policy_variant="pure",
        batch_size=8,
        device="cpu",
    )
    o, s = env.reset(seed=7)
    for _ in range(6):
        acts, lps = agent.select_actions(o, deterministic=False)
        # Verify exact log-prob consistency prior to optimization step
        t_obs = torch.tensor(np.stack([o[j] for j in range(4)]), dtype=torch.float32)
        t_act = torch.tensor(np.stack([acts[j] for j in range(4)]), dtype=torch.float32)
        with torch.no_grad():
            eval_lp, _ = agent.actor.evaluate_actions(t_obs, t_act)
        for j in range(4):
            assert abs(float(eval_lp[j].item()) - lps[j]) < 1e-4

        v = agent.get_value(s)
        no, ns, r, d, inf = env.step(acts)
        agent.buffer.add(o, s, acts, lps, r, d, v, terminated=inf["terminated"], was_arrived_dict=inf["was_arrived"])
        o, s = no, ns

    agent.buffer.finish_episode(last_value=agent.get_value(s), terminated=False)
    agent.buffer.compute_returns_and_advantages()
    diag = agent.update()
    for key in ("actor_loss", "critic_loss", "explained_variance", "entropy", "approx_kl", "clip_fraction", "actor_grad_norm", "critic_grad_norm"):
        assert key in diag and np.isfinite(diag[key])


def test_multi_episode_gae_no_cross_episode_leakage():
    buf = RolloutBuffer(obs_dim=4, state_dim=8, num_uavs=2)
    dummy_o = {0: np.zeros(4, dtype=np.float32), 1: np.zeros(4, dtype=np.float32)}
    dummy_a = {0: np.zeros(3, dtype=np.float32), 1: np.zeros(3, dtype=np.float32)}
    dummy_lp = {0: -1.0, 1: -1.0}
    dummy_s = np.zeros(8, dtype=np.float32)

    # Episode 1: reward 1.0, terminated=True -> zero future leakage from Episode 2
    buf.add(dummy_o, dummy_s, dummy_a, dummy_lp, reward=1.0, done=True, value=0.0, terminated=True)
    buf.finish_episode(last_value=999.0, terminated=True)

    # Episode 2: reward 50.0, truncated (terminated=False, bootstrap=10.0)
    buf.add(dummy_o, dummy_s, dummy_a, dummy_lp, reward=50.0, done=True, value=2.0, terminated=False)
    buf.finish_episode(last_value=10.0, terminated=False)

    buf.compute_returns_and_advantages(gamma=0.9, gae_lambda=0.95)
    assert abs(float(buf.advantages[0]) - 1.0) < 1e-5, f"Ep1 leaked into Ep2: {buf.advantages}"
    assert abs(float(buf.advantages[1]) - (50.0 + 0.9 * 10.0 - 2.0)) < 1e-5


def test_ippo_independent_per_agent_values_and_advantages():
    buf = IPPORolloutBuffer(obs_dim=4, num_uavs=4)
    o = {j: np.zeros(4, dtype=np.float32) for j in range(4)}
    a = {j: np.zeros(3, dtype=np.float32) for j in range(4)}
    lp = {j: -1.0 for j in range(4)}
    vals = {j: 0.0 for j in range(4)}
    rew = {0: 20.0, 1: -15.0, 2: 2.0, 3: 0.0}

    buf.add(o, a, lp, rew, done=True, values_dict=vals, terminated=True)
    buf.finish_episode(terminated=True)
    buf.compute_returns_and_advantages(gamma=0.99, gae_lambda=0.95)

    # Must NEVER average across agents: each UAV retains its own independent return/advantage
    assert buf.advantages[0, 0] > 15.0
    assert buf.advantages[0, 1] < -10.0
    assert abs(float(buf.advantages[0, 2]) - 2.0) < 1e-5
    assert abs(float(buf.advantages[0, 3]) - 0.0) < 1e-5


def test_ippo_maddpg_cppo_update_smoke():
    cfg = get_preset_config("empty")
    env = MultiUAVEnv(cfg)

    ippo = IPPOAgent(env.obs_dim, num_uavs=4, batch_size=8, device="cpu")
    o, s = env.reset(seed=5)
    for _ in range(6):
        a, lp = ippo.select_actions(o)
        vs = ippo.get_values(o)
        no, ns, r, d, inf = env.step(a)
        ippo.buffer.add(o, a, lp, inf["individual_rewards"], d, vs, terminated=inf["terminated"], active_mask_dict=inf["was_arrived"])
        o, s = no, ns
    ippo.buffer.finish_episode(ippo.get_values(o), terminated=False)
    ippo.buffer.compute_returns_and_advantages()
    assert np.isfinite(ippo.update()["actor_loss"])

    cppo = CPPOAgent(env.state_dim, num_uavs=4, batch_size=8, device="cpu")
    o, s = env.reset(seed=6)
    for _ in range(6):
        a, a_arr, lp = cppo.select_actions(s)
        v = cppo.get_value(s)
        no, ns, r, d, inf = env.step(a)
        cppo.buffer.add(s, a_arr, lp, r, d, v, terminated=inf["terminated"])
        o, s = no, ns
    cppo.buffer.finish_episode(cppo.get_value(s), terminated=False)
    cppo.buffer.compute_returns_and_advantages()
    assert np.isfinite(cppo.update()["actor_loss"])

    maddpg = MADDPGAgent(env.obs_dim, env.state_dim, num_uavs=4, batch_size=4, device="cpu")
    o, s = env.reset(seed=7)
    for _ in range(6):
        a = maddpg.select_actions(o)
        no, ns, r, d, _ = env.step(a)
        maddpg.buffer.add(o, s, a, r, no, ns, d)
        o, s = no, ns
    assert np.isfinite(maddpg.update()["critic_loss"])
