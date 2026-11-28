"""Navigation-Only Off-Policy MADDPG Implementation for Multi-UAV 3D Navigation.

Implements deterministic continuous 3D actors paired with a centralized joint-action
critic Q(s, a_0, ..., a_{N-1}), soft target networks, experience replay, and
strict checkpoint schema validation. Zero MEC / Gumbel-Softmax offloading heads.
"""

from typing import Any, Dict, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from env.observation_builder import NAV_SCHEMA_VERSION
from models.mappo import IncompatibleCheckpointError
from utils.device import DeviceManager


class MADDPGActor(nn.Module):
    """Deterministic continuous 3D movement policy for MADDPG."""

    def __init__(
        self,
        obs_dim: int,
        hidden_dim: int = 128,
        v_max: float = 15.0,
        delta_t: float = 1.0,
        action_scale: Optional[float] = None,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.hidden_dim = int(hidden_dim)
        self.action_scale = float(action_scale if action_scale is not None else (float(v_max) * float(delta_t)))

        self.net = nn.Sequential(
            nn.Linear(self.obs_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 3),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(obs)) * self.action_scale


class MADDPGCritic(nn.Module):
    """Centralized joint-action Critic Q(global_state, all_3D_actions)."""

    def __init__(self, state_dim: int, total_action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.state_dim = int(state_dim)
        self.total_action_dim = int(total_action_dim)
        self.hidden_dim = int(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(self.state_dim + self.total_action_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 1),
        )

    def forward(self, state: torch.Tensor, joint_actions: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([state, joint_actions], dim=-1)).squeeze(-1)


class ReplayBuffer:
    """Fixed-size ring experience replay buffer for off-policy continuous MADDPG."""

    def __init__(self, capacity: int = 100000, obs_dim: int = 53, state_dim: int = 99, num_uavs: int = 4):
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.state_dim = int(state_dim)
        self.num_uavs = int(num_uavs)
        self.ptr = 0
        self.size = 0

        self.obs = np.zeros((self.capacity, self.num_uavs, self.obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, self.num_uavs, self.obs_dim), dtype=np.float32)
        self.states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.next_states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity, self.num_uavs, 3), dtype=np.float32)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.dones = np.zeros(self.capacity, dtype=np.float32)

    def add(
        self,
        obs_dict: Dict[int, np.ndarray],
        state: np.ndarray,
        actions_dict: Dict[int, np.ndarray],
        reward: float,
        next_obs_dict: Dict[int, np.ndarray],
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.obs[self.ptr] = np.stack([obs_dict[j] for j in range(self.num_uavs)], axis=0)
        self.next_obs[self.ptr] = np.stack([next_obs_dict[j] for j in range(self.num_uavs)], axis=0)
        self.states[self.ptr] = state
        self.next_states[self.ptr] = next_state
        self.actions[self.ptr] = np.stack([np.asarray(actions_dict[j], dtype=np.float32) for j in range(self.num_uavs)], axis=0)
        self.rewards[self.ptr] = float(reward)
        self.dones[self.ptr] = 1.0 if done else 0.0
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> Tuple[np.ndarray, ...]:
        idxs = np.random.randint(0, self.size, size=min(batch_size, self.size))
        return (
            self.obs[idxs],
            self.states[idxs],
            self.actions[idxs],
            self.rewards[idxs],
            self.next_obs[idxs],
            self.next_states[idxs],
            self.dones[idxs],
        )


class MADDPGAgent:
    """Off-Policy MADDPG Agent for Navigation-Only Multi-UAV Baseline."""

    algorithm_name = "maddpg"

    def __init__(
        self,
        obs_dim: int,
        state_dim: int,
        num_uavs: int = 4,
        hidden_dim: int = 128,
        critic_hidden_dim: Optional[int] = None,
        v_max: float = 15.0,
        delta_t: float = 1.0,
        actor_lr: float = 1e-4,
        critic_lr: float = 5e-4,
        gamma: float = 0.99,
        tau: float = 0.01,
        batch_size: int = 128,
        max_grad_norm: float = 0.5,
        device: str = "auto",
    ):
        self.device = DeviceManager.select_device(device)
        self.obs_dim = int(obs_dim)
        self.state_dim = int(state_dim)
        self.num_uavs = int(num_uavs)
        self.hidden_dim = int(hidden_dim)
        self.critic_hidden_dim = int(critic_hidden_dim if critic_hidden_dim is not None else hidden_dim)
        self.v_max = float(v_max)
        self.delta_t = float(delta_t)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.batch_size = int(batch_size)
        self.max_grad_norm = float(max_grad_norm)
        self.total_action_dim = 3 * self.num_uavs
        self.noise_std = 0.25 * (self.v_max * self.delta_t)

        self.actor = MADDPGActor(self.obs_dim, self.hidden_dim, self.v_max, self.delta_t).to(self.device)
        self.actor_target = MADDPGActor(self.obs_dim, self.hidden_dim, self.v_max, self.delta_t).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())

        self.critic = MADDPGCritic(self.state_dim, self.total_action_dim, self.critic_hidden_dim).to(self.device)
        self.critic_target = MADDPGCritic(self.state_dim, self.total_action_dim, self.critic_hidden_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_opt = optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=critic_lr)
        self.buffer = ReplayBuffer(obs_dim=self.obs_dim, state_dim=self.state_dim, num_uavs=self.num_uavs)

    @torch.no_grad()
    def select_actions(
        self, obs_dict: Dict[int, np.ndarray], deterministic: bool = False
    ) -> Dict[int, np.ndarray]:
        obs_batch = np.stack([np.asarray(obs_dict[j], dtype=np.float32) for j in range(self.num_uavs)], axis=0)
        if obs_batch.shape[1] != self.obs_dim:
            raise ValueError(f"MADDPG obs_dim mismatch: expected {self.obs_dim}, got {obs_batch.shape[1]}.")
        t_obs = torch.tensor(obs_batch, dtype=torch.float32, device=self.device)
        moves = self.actor(t_obs).cpu().numpy().astype(np.float32)

        actions: Dict[int, np.ndarray] = {}
        max_disp = self.actor.action_scale
        for j in range(self.num_uavs):
            act = moves[j]
            if not deterministic:
                act = np.clip(act + np.random.normal(0.0, self.noise_std, size=3), -max_disp, max_disp).astype(np.float32)
            actions[j] = act
        return actions

    def update(self) -> Dict[str, float]:
        if self.buffer.size < self.batch_size:
            return {"actor_loss": 0.0, "critic_loss": 0.0, "actor_grad_norm": 0.0, "critic_grad_norm": 0.0}

        obs_b, st_b, act_b, rew_b, nobs_b, nst_b, done_b = self.buffer.sample(self.batch_size)
        obs_t = torch.tensor(obs_b, dtype=torch.float32, device=self.device)
        st_t = torch.tensor(st_b, dtype=torch.float32, device=self.device)
        act_t = torch.tensor(act_b, dtype=torch.float32, device=self.device).reshape(-1, self.total_action_dim)
        rew_t = torch.tensor(rew_b, dtype=torch.float32, device=self.device)
        nobs_t = torch.tensor(nobs_b, dtype=torch.float32, device=self.device)
        nst_t = torch.tensor(nst_b, dtype=torch.float32, device=self.device)
        done_t = torch.tensor(done_b, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            next_acts = self.actor_target(nobs_t.reshape(-1, self.obs_dim)).reshape(-1, self.total_action_dim)
            target_q = rew_t + self.gamma * (1.0 - done_t) * self.critic_target(nst_t, next_acts)

        curr_q = self.critic(st_t, act_t)
        critic_loss = nn.functional.mse_loss(curr_q, target_q)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        c_gn = float(nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm).item())
        self.critic_opt.step()

        pred_acts = self.actor(obs_t.reshape(-1, self.obs_dim)).reshape(-1, self.total_action_dim)
        actor_loss = -self.critic(st_t, pred_acts).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        a_gn = float(nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm).item())
        self.actor_opt.step()

        for tp, p in zip(self.actor_target.parameters(), self.actor.parameters()):
            tp.data.copy_(self.tau * p.data + (1.0 - self.tau) * tp.data)
        for tp, p in zip(self.critic_target.parameters(), self.critic.parameters()):
            tp.data.copy_(self.tau * p.data + (1.0 - self.tau) * tp.data)

        return {
            "actor_loss": float(actor_loss.item()),
            "critic_loss": float(critic_loss.item()),
            "actor_grad_norm": a_gn,
            "critic_grad_norm": c_gn,
        }

    def save_checkpoint(self, path: str, extra_metadata: Optional[Dict[str, Any]] = None) -> None:
        DeviceManager.safe_save_checkpoint(
            {
                "schema_version": NAV_SCHEMA_VERSION,
                "algorithm": self.algorithm_name,
                "obs_dim": int(self.obs_dim),
                "state_dim": int(self.state_dim),
                "num_uavs": int(self.num_uavs),
                "hidden_dim": int(self.hidden_dim),
                "critic_hidden_dim": int(self.critic_hidden_dim),
                "action_dim": 3,
                "has_path_context": False,
                "actor_state_dict": self.actor.state_dict(),
                "critic_state_dict": self.critic.state_dict(),
                "extra_metadata": extra_metadata or {},
            },
            path,
        )

    def load_checkpoint(self, path: str, actor_only: bool = False) -> Dict[str, Any]:
        ckpt = DeviceManager.safe_load_checkpoint(path, self.device)
        if not isinstance(ckpt, dict) or ckpt.get("schema_version") != NAV_SCHEMA_VERSION:
            raise IncompatibleCheckpointError(f"Checkpoint '{path}' does not match navigation-only schema.")
        if ckpt.get("algorithm") != self.algorithm_name:
            raise IncompatibleCheckpointError(
                f"Checkpoint '{path}' is for {ckpt.get('algorithm')!r}, expected {self.algorithm_name!r}."
            )
        if ckpt.get("obs_dim") != self.obs_dim or ckpt.get("state_dim") != self.state_dim or ckpt.get("num_uavs") != self.num_uavs or ckpt.get("hidden_dim") != self.hidden_dim:
            raise IncompatibleCheckpointError(
                f"Incompatible MADDPG checkpoint '{path}': obs_dim={ckpt.get('obs_dim')}, "
                f"state_dim={ckpt.get('state_dim')}, num_uavs={ckpt.get('num_uavs')}."
            )
        self.actor.load_state_dict(ckpt["actor_state_dict"], strict=True)
        self.actor_target.load_state_dict(self.actor.state_dict())
        if not actor_only and "critic_state_dict" in ckpt:
            self.critic.load_state_dict(ckpt["critic_state_dict"], strict=True)
            self.critic_target.load_state_dict(self.critic.state_dict())
        return ckpt
