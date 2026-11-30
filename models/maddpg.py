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
        v_max: float = 5.0,
        delta_t: float = 0.5,
        action_scale: Optional[float] = None,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.hidden_dim = int(hidden_dim)
        self.action_scale = float(action_scale if action_scale is not None else 1.0)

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

    def __init__(self, capacity: int = 100000, obs_dim: int = 57, state_dim: int = 137, num_uavs: int = 4):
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
        self.terminateds = np.zeros(self.capacity, dtype=np.float32)
        self.active_masks = np.ones((self.capacity, self.num_uavs), dtype=np.float32)

    def add(
        self,
        obs_dict: Dict[int, np.ndarray],
        state: np.ndarray,
        actions_dict: Dict[int, np.ndarray],
        reward: float,
        next_obs_dict: Dict[int, np.ndarray],
        next_state: np.ndarray,
        done: bool,
        terminated: Optional[bool] = None,
        was_arrived_dict: Optional[Dict[int, bool]] = None,
    ) -> None:
        is_term = bool(done) if terminated is None else bool(terminated)
        self.obs[self.ptr] = np.stack([obs_dict[j] for j in range(self.num_uavs)], axis=0)
        self.next_obs[self.ptr] = np.stack([next_obs_dict[j] for j in range(self.num_uavs)], axis=0)
        self.states[self.ptr] = state
        self.next_states[self.ptr] = next_state
        self.actions[self.ptr] = np.stack([np.asarray(actions_dict[j], dtype=np.float32) for j in range(self.num_uavs)], axis=0)
        self.rewards[self.ptr] = float(reward)
        self.dones[self.ptr] = 1.0 if done else 0.0
        self.terminateds[self.ptr] = 1.0 if is_term else 0.0
        if was_arrived_dict is not None:
            self.active_masks[self.ptr] = np.array(
                [0.0 if bool(was_arrived_dict.get(j, False)) else 1.0 for j in range(self.num_uavs)],
                dtype=np.float32,
            )
        else:
            self.active_masks[self.ptr] = 1.0
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def add_batch(
        self,
        obs_arr: np.ndarray,
        states_arr: np.ndarray,
        acts_arr: np.ndarray,
        rewards_arr: np.ndarray,
        next_obs_arr: np.ndarray,
        next_states_arr: np.ndarray,
        dones_arr: np.ndarray,
        terms_arr: np.ndarray,
        active_mask_arr: Optional[np.ndarray] = None,
    ) -> None:
        E = int(obs_arr.shape[0])
        for e in range(E):
            self.obs[self.ptr] = obs_arr[e]
            self.next_obs[self.ptr] = next_obs_arr[e]
            self.states[self.ptr] = states_arr[e]
            self.next_states[self.ptr] = next_states_arr[e]
            self.actions[self.ptr] = acts_arr[e]
            self.rewards[self.ptr] = float(rewards_arr[e])
            self.dones[self.ptr] = 1.0 if dones_arr[e] else 0.0
            self.terminateds[self.ptr] = 1.0 if terms_arr[e] else 0.0
            self.active_masks[self.ptr] = (
                np.asarray(active_mask_arr[e], dtype=np.float32)
                if active_mask_arr is not None
                else 1.0
            )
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
            self.terminateds[idxs],
            self.active_masks[idxs],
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
        v_max: float = 5.0,
        delta_t: float = 0.5,
        d_safe: float = 5.0,
        reach_tolerance: float = 2.0,
        sensing_radius: float = 25.0,
        action_scale: Optional[float] = None,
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
        self.d_safe = float(d_safe)
        self.reach_tolerance = float(reach_tolerance)
        self.sensing_radius = float(sensing_radius)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.batch_size = int(batch_size)
        self.max_grad_norm = float(max_grad_norm)
        self.total_action_dim = 3 * self.num_uavs
        self.noise_std = 0.25

        self.actor = MADDPGActor(self.obs_dim, self.hidden_dim, self.v_max, self.delta_t, action_scale=action_scale).to(self.device)
        self.action_scale = float(self.actor.action_scale)
        self.actor_target = MADDPGActor(self.obs_dim, self.hidden_dim, self.v_max, self.delta_t, action_scale=action_scale).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())

        self.critic = MADDPGCritic(self.state_dim, self.total_action_dim, self.critic_hidden_dim).to(self.device)
        self.critic_target = MADDPGCritic(self.state_dim, self.total_action_dim, self.critic_hidden_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_opt = optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=critic_lr)
        self.buffer = ReplayBuffer(obs_dim=self.obs_dim, state_dim=self.state_dim, num_uavs=self.num_uavs)

    @torch.no_grad()
    def select_actions_batch(self, obs_batch: np.ndarray, deterministic: bool = False) -> np.ndarray:
        obs_arr = np.asarray(obs_batch, dtype=np.float32)
        orig_shape = obs_arr.shape
        t_obs = torch.as_tensor(obs_arr.reshape(-1, self.obs_dim), dtype=torch.float32, device=self.device)
        moves = self.actor(t_obs).cpu().numpy().astype(np.float32).reshape(*orig_shape[:-1], 3)
        if not deterministic:
            max_disp = self.actor.action_scale
            moves = np.clip(moves + np.random.normal(0.0, self.noise_std, size=moves.shape), -max_disp, max_disp).astype(np.float32)
        return moves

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

        obs_b, st_b, act_b, rew_b, nobs_b, nst_b, _done_b, term_b, mask_b = self.buffer.sample(self.batch_size)
        obs_t = torch.as_tensor(obs_b, dtype=torch.float32, device=self.device)
        st_t = torch.as_tensor(st_b, dtype=torch.float32, device=self.device)
        act_t = torch.as_tensor(act_b, dtype=torch.float32, device=self.device).reshape(-1, self.total_action_dim)
        rew_t = torch.as_tensor(rew_b, dtype=torch.float32, device=self.device)
        nobs_t = torch.as_tensor(nobs_b, dtype=torch.float32, device=self.device)
        nst_t = torch.as_tensor(nst_b, dtype=torch.float32, device=self.device)
        # Distinguish genuine terminal states from episode time-limit truncations!
        term_t = torch.as_tensor(term_b, dtype=torch.float32, device=self.device)
        mask_t = torch.as_tensor(mask_b, dtype=torch.float32, device=self.device).unsqueeze(-1)  # (B, N, 1)

        with torch.no_grad():
            next_acts = (self.actor_target(nobs_t.reshape(-1, self.obs_dim)).reshape(-1, self.num_uavs, 3) * mask_t).reshape(-1, self.total_action_dim)
            target_q = rew_t + self.gamma * (1.0 - term_t) * self.critic_target(nst_t, next_acts)

        curr_q = self.critic(st_t, act_t)
        critic_loss = nn.functional.mse_loss(curr_q, target_q)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        c_gn = float(nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm).item())
        self.critic_opt.step()

        pred_acts = (self.actor(obs_t.reshape(-1, self.obs_dim)).reshape(-1, self.num_uavs, 3) * mask_t).reshape(-1, self.total_action_dim)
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
                "action_scale": float(self.action_scale),
                "has_path_context": False,
                "sensing_radius": float(self.sensing_radius),
                "v_max": float(self.v_max),
                "delta_t": float(self.delta_t),
                "d_safe": float(self.d_safe),
                "reach_tolerance": float(self.reach_tolerance),
                "noise_std": float(self.noise_std),
                "actor_state_dict": self.actor.state_dict(),
                "critic_state_dict": self.critic.state_dict(),
                "actor_optimizer": self.actor_opt.state_dict(),
                "critic_optimizer": self.critic_opt.state_dict(),
                "extra_metadata": extra_metadata or {},
            },
            path,
        )

    def load_checkpoint(
        self,
        path: str,
        actor_only: bool = False,
        load_optimizers: bool = False,
    ) -> Dict[str, Any]:
        ckpt = DeviceManager.safe_load_checkpoint(path, self.device)
        if not isinstance(ckpt, dict) or ckpt.get("schema_version") != NAV_SCHEMA_VERSION:
            raise IncompatibleCheckpointError(f"Checkpoint '{path}' does not match navigation-only schema.")
        if ckpt.get("algorithm") != self.algorithm_name:
            raise IncompatibleCheckpointError(
                f"Checkpoint '{path}' is for {ckpt.get('algorithm')!r}, expected {self.algorithm_name!r}."
            )
        errors = []
        if ckpt.get("obs_dim") != self.obs_dim:
            errors.append(f"obs_dim={ckpt.get('obs_dim')} != expected {self.obs_dim}")
        if not actor_only and ckpt.get("state_dim") != self.state_dim:
            errors.append(f"state_dim={ckpt.get('state_dim')} != expected {self.state_dim}")
        if ckpt.get("num_uavs") != self.num_uavs:
            errors.append(f"num_uavs={ckpt.get('num_uavs')} != expected {self.num_uavs}")
        if ckpt.get("hidden_dim") != self.hidden_dim:
            errors.append(f"hidden_dim={ckpt.get('hidden_dim')} != expected {self.hidden_dim}")
        if not actor_only and ckpt.get("critic_hidden_dim", ckpt.get("hidden_dim")) != self.critic_hidden_dim:
            errors.append(f"critic_hidden_dim={ckpt.get('critic_hidden_dim')} != expected {self.critic_hidden_dim}")
        if "action_scale" in ckpt and abs(float(ckpt["action_scale"]) - self.action_scale) > 1e-4:
            errors.append(f"action_scale={ckpt['action_scale']} != expected {self.action_scale}")
        if "sensing_radius" in ckpt and abs(float(ckpt["sensing_radius"]) - self.sensing_radius) > 1e-3:
            errors.append(f"sensing_radius={ckpt['sensing_radius']} != expected {self.sensing_radius}")
        if "v_max" in ckpt and abs(float(ckpt["v_max"]) - self.v_max) > 1e-3:
            errors.append(f"v_max={ckpt['v_max']} != expected {self.v_max}")
        if "delta_t" in ckpt and abs(float(ckpt["delta_t"]) - self.delta_t) > 1e-4:
            errors.append(f"delta_t={ckpt['delta_t']} != expected {self.delta_t}")
        if "d_safe" in ckpt and abs(float(ckpt["d_safe"]) - self.d_safe) > 1e-3:
            errors.append(f"d_safe={ckpt['d_safe']} != expected {self.d_safe}")
        if "reach_tolerance" in ckpt and abs(float(ckpt["reach_tolerance"]) - self.reach_tolerance) > 1e-3:
            errors.append(f"reach_tolerance={ckpt['reach_tolerance']} != expected {self.reach_tolerance}")
        if errors:
            raise IncompatibleCheckpointError(f"Incompatible MADDPG checkpoint '{path}': " + "; ".join(errors))

        self.actor.load_state_dict(ckpt["actor_state_dict"], strict=True)
        self.actor_target.load_state_dict(self.actor.state_dict())
        if not actor_only and "critic_state_dict" in ckpt:
            self.critic.load_state_dict(ckpt["critic_state_dict"], strict=True)
            self.critic_target.load_state_dict(self.critic.state_dict())
        if "noise_std" in ckpt:
            self.noise_std = float(ckpt["noise_std"])
        if load_optimizers and not actor_only:
            if "actor_optimizer" in ckpt:
                self.actor_opt.load_state_dict(ckpt["actor_optimizer"])
            if "critic_optimizer" in ckpt:
                self.critic_opt.load_state_dict(ckpt["critic_optimizer"])
        return ckpt
