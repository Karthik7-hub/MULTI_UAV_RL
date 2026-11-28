"""Tests for Strict Navigation-Only Checkpoint Compatibility & Zero Silent Adaptation."""

import glob
import os
import tempfile
import pytest

from models import IncompatibleCheckpointError, IPPOAgent, MAPPOAgent


def test_legacy_mec_checkpoints_strictly_rejected():
    legacy_pts = sorted(glob.glob(os.path.join("results", "checkpoints", "*.pt")))
    if not legacy_pts:
        pytest.skip("No legacy MEC checkpoints found under results/checkpoints")
    agent = MAPPOAgent(obs_dim=57, state_dim=137, num_uavs=4, policy_variant="pure", device="cpu")
    with pytest.raises(IncompatibleCheckpointError):
        agent.load_checkpoint(legacy_pts[0])


def test_mismatched_obs_state_variant_and_uav_count_rejected():
    agent = MAPPOAgent(
        obs_dim=72,
        state_dim=197,
        num_uavs=4,
        hidden_dim=128,
        critic_hidden_dim=128,
        policy_variant="hpa_residual",
        has_path_context=True,
        device="cpu",
    )
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "nav_ckpt.pt")
        agent.save_checkpoint(path)

        # Exact roundtrip succeeds
        agent.load_checkpoint(path)

        # Obs dim mismatch -> IncompatibleCheckpointError
        bad_obs = MAPPOAgent(obs_dim=57, state_dim=137, num_uavs=4, policy_variant="pure", device="cpu")
        with pytest.raises(IncompatibleCheckpointError):
            bad_obs.load_checkpoint(path)

        # Policy variant mismatch -> IncompatibleCheckpointError
        bad_var = MAPPOAgent(
            obs_dim=72, state_dim=197, num_uavs=4, policy_variant="astar_residual", has_path_context=True, device="cpu"
        )
        with pytest.raises(IncompatibleCheckpointError):
            bad_var.load_checkpoint(path, strict_variant=True)

        # Critic hidden dim mismatch -> IncompatibleCheckpointError (unless actor_only=True)
        bad_ch = MAPPOAgent(
            obs_dim=72, state_dim=197, num_uavs=4, hidden_dim=128, critic_hidden_dim=256,
            policy_variant="hpa_residual", has_path_context=True, device="cpu"
        )
        with pytest.raises(IncompatibleCheckpointError):
            bad_ch.load_checkpoint(path, actor_only=False)
        bad_ch.load_checkpoint(path, actor_only=True)

        # Algorithm cross-load rejected
        ippo = IPPOAgent(obs_dim=72, num_uavs=4, device="cpu")
        with pytest.raises(IncompatibleCheckpointError):
            ippo.load_checkpoint(path)
