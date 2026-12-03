"""Navigation-Only MAPPO (CTDE) Implementation for Multi-UAV 3D Navigation.

Features:
- Pure continuous 3D Gaussian movement policy (`pure`, `residual`, `astar_residual`, `hpa_residual`)
  with ZERO MEC / offloading heads, ZERO categorical offloading log-probs, and ZERO APF leakage
  in `pure`, `astar_residual`, and `hpa_residual`.
- Exact raw-action storage & exact Gaussian log-probability evaluation (zero clip distortion).
- Multi-episode `RolloutBuffer` with exact per-episode GAE resetting and truncation bootstrapping.
- Configurable centralized critic (`critic_hidden_dim`: 128 or 256) with LayerNorm.
- Optional running return/value normalization (`RunningMeanStd`).
- Strict checkpoint compatibility verification raising `IncompatibleCheckpointError`
  (never silently slicing/adapting mismatched dimensions or legacy MEC checkpoints).
- Comprehensive PPO / critic diagnostics (`actor_loss`, `critic_loss`, `explained_variance`,
  `entropy`, `approx_kl`, `clip_fraction`, `actor_grad_norm`, `critic_grad_norm`).
"""

import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal

from env.observation_builder import NAV_SCHEMA_VERSION
from utils.device import DeviceManager


class IncompatibleCheckpointError(RuntimeError):
    """Raised when a model checkpoint does not match target navigation schema or architecture."""


VALID_POLICY_VARIANTS = ("pure", "residual", "astar_residual", "hpa_residual")


class RunningMeanStd:
    """Numerically stable running mean and variance tracker (Welford / Chan parallel form)."""

    def __init__(self, epsilon: float = 1e-4):
        self.mean = 0.0
        self.var = 1.0
        self.count = float(epsilon)

    def update(self, x: np.ndarray) -> None:
        arr = np.asarray(x, dtype=np.float64).ravel()
        if arr.size == 0:
            return
        batch_mean = float(np.mean(arr))
        batch_var = float(np.var(arr))
        batch_count = float(arr.size)

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta ** 2) * self.count * batch_count / tot_count
        self.mean = new_mean
        self.var = max(1e-6, m2 / tot_count)
        self.count = tot_count

    @property
    def std(self) -> float:
        return float(math.sqrt(max(1e-6, self.var)))

    def state_dict(self) -> Dict[str, float]:
        return {"mean": float(self.mean), "var": float(self.var), "count": float(self.count)}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.mean = float(state.get("mean", 0.0))
        self.var = float(state.get("var", 1.0))
        self.count = float(state.get("count", 1e-4))


def _orthogonal_init(layer: nn.Module, gain: float = math.sqrt(2.0)) -> None:
    if isinstance(layer, nn.Linear):
        nn.init.orthogonal_(layer.weight, gain=gain)
        if layer.bias is not None:
            nn.init.constant_(layer.bias, 0.0)


class ActorNetwork(nn.Module):
    """Decentralized continuous 3D movement policy shared across UAVs."""

    def __init__(
        self,
        obs_dim: int,
        hidden_dim: int = 128,
        v_max: float = 5.0,
        delta_t: float = 0.5,
        policy_variant: str = "pure",
        action_scale: Optional[float] = None,
        bounded_gaussian: bool = False,
        use_layer_norm: bool = False,
    ):
        super().__init__()
        if policy_variant not in VALID_POLICY_VARIANTS:
            raise ValueError(
                f"Unknown policy_variant '{policy_variant}'. Must be one of {VALID_POLICY_VARIANTS}."
            )
        self.obs_dim = int(obs_dim)
        self.hidden_dim = int(hidden_dim)
        self.v_max = float(v_max)
        self.delta_t = float(delta_t)
        self.policy_variant = str(policy_variant)
        self.action_scale = float(action_scale if action_scale is not None else 1.0)
        self.bounded_gaussian = bool(bounded_gaussian)
        self.use_layer_norm = bool(use_layer_norm)

        layers: List[nn.Module] = [nn.Linear(self.obs_dim, self.hidden_dim)]
        if self.use_layer_norm:
            layers.append(nn.LayerNorm(self.hidden_dim))
        layers.extend([nn.Tanh(), nn.Linear(self.hidden_dim, self.hidden_dim)])
        if self.use_layer_norm:
            layers.append(nn.LayerNorm(self.hidden_dim))
        layers.append(nn.Tanh())
        self.move_backbone = nn.Sequential(*layers)
        self.move_mean_head = nn.Linear(self.hidden_dim, 3)

        if self.bounded_gaussian:
            init_log_std = -0.5 if policy_variant in ("astar_residual", "hpa_residual") else -0.4
        else:
            init_log_std = -1.3 if policy_variant in ("astar_residual", "hpa_residual") else -0.5
        self.move_log_std = nn.Parameter(torch.full((3,), init_log_std))

        for m in self.move_backbone:
            _orthogonal_init(m, gain=math.sqrt(2.0))
        _orthogonal_init(self.move_mean_head, gain=0.01)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.move_backbone(obs)
        raw_head = self.move_mean_head(feat)
        move_mean = raw_head if self.bounded_gaussian else (torch.tanh(raw_head) * self.action_scale)
        clamped_log_std = torch.clamp(self.move_log_std, -4.0, 0.5).expand_as(move_mean)
        move_std = torch.exp(clamped_log_std)
        return move_mean, move_std

    def sample_action(
        self, obs: torch.Tensor, deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Samples continuous 3D action and exact corresponding Gaussian (or tanh-Jacobian) log-prob."""
        move_mean, move_std = self.forward(obs)
        dist = Normal(move_mean, move_std)
        if not self.bounded_gaussian:
            action = move_mean if deterministic else dist.sample()
            log_prob = dist.log_prob(action).sum(dim=-1)
            return action, log_prob

        scale = max(1e-6, float(self.action_scale))
        if deterministic:
            tanh_u = torch.tanh(move_mean)
            action = tanh_u * scale
            u = torch.clamp(tanh_u, -0.999999, 0.999999).atanh()
        else:
            u = dist.rsample()
            tanh_u = torch.tanh(u)
            action = tanh_u * scale
        log_prob_u = dist.log_prob(u).sum(dim=-1)
        log_det = (torch.log(torch.clamp(1.0 - tanh_u.pow(2), min=1e-6)) + math.log(scale)).sum(dim=-1)
        return action, (log_prob_u - log_det)

    def evaluate_actions(
        self, obs: torch.Tensor, raw_actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluates exact log_prob and entropy for stored actions."""
        move_mean, move_std = self.forward(obs)
        dist = Normal(move_mean, move_std)
        if not self.bounded_gaussian:
            log_prob = dist.log_prob(raw_actions).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1)
            return log_prob, entropy

        scale = max(1e-6, float(self.action_scale))
        tanh_u = torch.clamp(raw_actions / scale, -0.999999, 0.999999)
        u = tanh_u.atanh()
        log_prob_u = dist.log_prob(u).sum(dim=-1)
        log_det = (torch.log(torch.clamp(1.0 - tanh_u.pow(2), min=1e-6)) + math.log(scale)).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return (log_prob_u - log_det), entropy


class CriticNetwork(nn.Module):
    """Centralized MAPPO Value Network consuming global navigation fleet state."""

    def __init__(self, state_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.state_dim = int(state_dim)
        self.hidden_dim = int(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(self.state_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.hidden_dim, 1),
        )
        for m in self.net[:-1]:
            if isinstance(m, nn.Linear):
                _orthogonal_init(m, gain=math.sqrt(2.0))
        _orthogonal_init(self.net[-1], gain=1.0)

    def forward(self, global_state: torch.Tensor) -> torch.Tensor:
        return self.net(global_state).squeeze(-1)


class RolloutBuffer:
    """Multi-episode & Vectorized Multi-Env CTDE Rollout Buffer with exact GAE boundaries."""

    def __init__(self, obs_dim: int, state_dim: int, num_uavs: int = 4, num_envs: int = 1):
        self.obs_dim = int(obs_dim)
        self.state_dim = int(state_dim)
        self.num_uavs = int(num_uavs)
        self.num_envs = int(num_envs)
        self.clear()

    def clear(self) -> None:
        self.obs: List[np.ndarray] = []
        self.states: List[np.ndarray] = []
        self.actions: List[np.ndarray] = []
        self.log_probs: List[np.ndarray] = []
        self.rewards: List[Any] = []
        self.dones: List[Any] = []
        self.values: List[Any] = []
        self.active_masks: List[np.ndarray] = []
        self.episode_ends: List[Any] = []
        self.terminateds: List[Any] = []
        self.boundary_next_vals: List[Any] = []
        self.is_batch_mode: bool = False
        self.advantages: Optional[np.ndarray] = None
        self.returns: Optional[np.ndarray] = None

    def __len__(self) -> int:
        return len(self.rewards)

    def add(
        self,
        obs_dict: Dict[int, np.ndarray],
        state: np.ndarray,
        actions_dict: Dict[int, np.ndarray],
        log_probs_dict: Dict[int, float],
        reward: float,
        done: bool,
        value: float,
        terminated: Optional[bool] = None,
        next_value: float = 0.0,
        was_arrived_dict: Optional[Dict[int, bool]] = None,
    ) -> None:
        obs_arr = np.stack([np.asarray(obs_dict[j], dtype=np.float32) for j in range(self.num_uavs)], axis=0)
        act_arr = np.stack([np.asarray(actions_dict[j], dtype=np.float32) for j in range(self.num_uavs)], axis=0)
        lp_arr = np.array([float(log_probs_dict[j]) for j in range(self.num_uavs)], dtype=np.float32)
        if was_arrived_dict is not None:
            mask_arr = np.array([0.0 if bool(was_arrived_dict.get(j, False)) else 1.0 for j in range(self.num_uavs)], dtype=np.float32)
        else:
            mask_arr = np.ones((self.num_uavs,), dtype=np.float32)

        is_end = bool(done)
        is_term = bool(done) if terminated is None else bool(terminated)
        b_next = 0.0 if (is_end and is_term) else (float(next_value) if is_end else 0.0)

        self.obs.append(obs_arr)
        self.states.append(np.asarray(state, dtype=np.float32))
        self.actions.append(act_arr)
        self.log_probs.append(lp_arr)
        self.rewards.append(float(reward))
        self.dones.append(1.0 if done else 0.0)
        self.values.append(float(value))
        self.active_masks.append(mask_arr)
        self.episode_ends.append(is_end)
        self.terminateds.append(is_term)
        self.boundary_next_vals.append(b_next)

    def add_batch(
        self,
        obs_arr: np.ndarray,
        states_arr: np.ndarray,
        acts_arr: np.ndarray,
        lp_arr: np.ndarray,
        rewards_arr: np.ndarray,
        dones_arr: np.ndarray,
        values_arr: np.ndarray,
        terms_arr: np.ndarray,
        next_vals_arr: np.ndarray,
        active_mask_arr: Optional[np.ndarray] = None,
    ) -> None:
        """Stores one vectorized transition across E parallel environments: (E, ...)."""
        self.is_batch_mode = True
        self.num_envs = int(obs_arr.shape[0])
        self.obs.append(np.asarray(obs_arr, dtype=np.float32))
        self.states.append(np.asarray(states_arr, dtype=np.float32))
        self.actions.append(np.asarray(acts_arr, dtype=np.float32))
        self.log_probs.append(np.asarray(lp_arr, dtype=np.float32))
        self.rewards.append(np.asarray(rewards_arr, dtype=np.float32))
        self.dones.append(np.asarray(dones_arr, dtype=np.float32))
        self.values.append(np.asarray(values_arr, dtype=np.float32))
        self.active_masks.append(
            np.asarray(active_mask_arr, dtype=np.float32)
            if active_mask_arr is not None
            else np.ones((self.num_envs, self.num_uavs), dtype=np.float32)
        )
        self.episode_ends.append(np.asarray(dones_arr, dtype=bool))
        self.terminateds.append(np.asarray(terms_arr, dtype=bool))
        self.boundary_next_vals.append(np.asarray(next_vals_arr, dtype=np.float32))

    def finish_episode(self, last_value: float = 0.0, terminated: bool = False) -> None:
        """Marks the most recently added step as an episode boundary for exact GAE."""
        if not self.rewards:
            return
        if self.is_batch_mode:
            self.episode_ends[-1] = np.ones((self.num_envs,), dtype=bool)
            self.terminateds[-1] = np.full((self.num_envs,), bool(terminated), dtype=bool)
            self.boundary_next_vals[-1] = (
                np.zeros((self.num_envs,), dtype=np.float32)
                if terminated
                else np.asarray(last_value, dtype=np.float32).reshape(self.num_envs)
            )
            return
        self.episode_ends[-1] = True
        self.terminateds[-1] = bool(terminated)
        self.boundary_next_vals[-1] = 0.0 if terminated else float(last_value)

    def compute_returns_and_advantages(
        self, last_value: Any = 0.0, gamma: float = 0.99, gae_lambda: float = 0.95
    ) -> None:
        T = len(self.rewards)
        if T == 0:
            self.advantages = np.zeros(0, dtype=np.float32)
            self.returns = np.zeros(0, dtype=np.float32)
            return

        if self.is_batch_mode:
            E = self.num_envs
            rews = np.asarray(self.rewards, dtype=np.float32)       # (T, E)
            vals = np.asarray(self.values, dtype=np.float32)        # (T, E)
            ends = np.asarray(self.episode_ends, dtype=bool).copy() # (T, E)
            terms = np.asarray(self.terminateds, dtype=bool).copy() # (T, E)
            bnv = np.asarray(self.boundary_next_vals, dtype=np.float32).copy()

            lv_arr = np.broadcast_to(np.asarray(last_value, dtype=np.float32), (E,))
            for e in range(E):
                if not ends[-1, e]:
                    ends[-1, e] = True
                    terms[-1, e] = False
                    bnv[-1, e] = float(lv_arr[e])

            adv = np.zeros((T, E), dtype=np.float32)
            gae = np.zeros((E,), dtype=np.float32)
            for t in reversed(range(T)):
                end_t = ends[t]
                gae = np.where(end_t, 0.0, gae)
                term_nv = np.where(terms[t], 0.0, bnv[t])
                next_v = np.where(end_t, term_nv, vals[t + 1] if t + 1 < T else term_nv)
                delta = rews[t] + gamma * next_v - vals[t]
                gae = delta + gamma * gae_lambda * gae
                adv[t] = gae

            self.advantages = adv
            self.returns = (adv + vals).astype(np.float32)
            return

        adv = np.zeros(T, dtype=np.float32)
        gae = 0.0

        end_flags = list(self.episode_ends)
        term_flags = list(self.terminateds)
        next_vals = list(self.boundary_next_vals)
        if not end_flags[-1]:
            end_flags[-1] = True
            term_flags[-1] = False
            next_vals[-1] = float(last_value)

        for t in reversed(range(T)):
            if end_flags[t]:
                gae = 0.0
                next_v = 0.0 if term_flags[t] else float(next_vals[t])
            else:
                next_v = float(self.values[t + 1])
            delta = float(self.rewards[t]) + gamma * next_v - float(self.values[t])
            gae = delta + gamma * gae_lambda * gae
            adv[t] = gae

        values_arr = np.asarray(self.values, dtype=np.float32)
        self.advantages = adv
        self.returns = (adv + values_arr).astype(np.float32)


class MAPPOAgent:
    """CTDE Multi-Agent Proximal Policy Optimization Agent (Navigation-Only)."""

    algorithm_name = "mappo"

    def __init__(
        self,
        obs_dim: int,
        state_dim: int,
        num_uavs: int = 4,
        hidden_dim: int = 128,
        critic_hidden_dim: int = 128,
        v_max: float = 5.0,
        delta_t: float = 0.5,
        d_safe: float = 5.0,
        reach_tolerance: float = 2.0,
        actor_lr: float = 3e-4,
        critic_lr: float = 1e-3,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        entropy_coef: float = 0.01,
        value_loss_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        ppo_epochs: int = 5,
        batch_size: int = 128,
        policy_variant: str = "pure",
        action_scale: Optional[float] = None,
        has_path_context: Optional[bool] = None,
        sensing_radius: float = 25.0,
        planner_type: str = "none",
        region_size: float = 25.0,
        voxel_resolution: float = 5.0,
        reward_mode: str = "route_independent",
        normalize_values: bool = False,
        bounded_gaussian: bool = False,
        use_layer_norm: bool = False,
        device: str = "auto",
    ):
        self.device = DeviceManager.select_device(device)
        self.obs_dim = int(obs_dim)
        self.state_dim = int(state_dim)
        self.num_uavs = int(num_uavs)
        self.hidden_dim = int(hidden_dim)
        self.critic_hidden_dim = int(critic_hidden_dim)
        self.v_max = float(v_max)
        self.delta_t = float(delta_t)
        self.d_safe = float(d_safe)
        self.reach_tolerance = float(reach_tolerance)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.clip_epsilon = float(clip_epsilon)
        self.entropy_coef = float(entropy_coef)
        self.value_loss_coef = float(value_loss_coef)
        self.max_grad_norm = float(max_grad_norm)
        self.ppo_epochs = int(ppo_epochs)
        self.batch_size = int(batch_size)
        self.policy_variant = str(policy_variant)
        self.has_path_context = (
            bool(policy_variant in ("astar_residual", "hpa_residual"))
            if has_path_context is None
            else bool(has_path_context)
        )
        self.sensing_radius = float(sensing_radius)
        self.planner_type = str(planner_type)
        self.region_size = float(region_size)
        self.voxel_resolution = float(voxel_resolution)
        self.reward_mode = str(reward_mode)
        self.normalize_values = bool(normalize_values)
        self.bounded_gaussian = bool(bounded_gaussian)
        self.use_layer_norm = bool(use_layer_norm)
        self.return_rms = RunningMeanStd()

        self.actor = ActorNetwork(
            obs_dim=self.obs_dim,
            hidden_dim=self.hidden_dim,
            v_max=self.v_max,
            delta_t=self.delta_t,
            policy_variant=self.policy_variant,
            action_scale=action_scale,
            bounded_gaussian=self.bounded_gaussian,
            use_layer_norm=self.use_layer_norm,
        ).to(self.device)
        self.action_scale = float(self.actor.action_scale)
        self.critic = CriticNetwork(
            state_dim=self.state_dim,
            hidden_dim=self.critic_hidden_dim,
        ).to(self.device)

        self.actor_opt = optim.Adam(self.actor.parameters(), lr=actor_lr, eps=1e-5)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=critic_lr, eps=1e-5)
        self.buffer = RolloutBuffer(self.obs_dim, self.state_dim, self.num_uavs)

    def _value_scale(self) -> float:
        return max(1e-3, float(self.return_rms.std)) if self.normalize_values else 1.0

    @torch.no_grad()
    def get_value(self, state: np.ndarray) -> float:
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        raw_v = float(self.critic(state_t).squeeze(0).item())
        return raw_v * self._value_scale()

    @torch.no_grad()
    def get_values_batch(self, state_batch: np.ndarray) -> np.ndarray:
        state_t = torch.as_tensor(state_batch, dtype=torch.float32, device=self.device)
        vals = self.critic(state_t).cpu().numpy().astype(np.float32)
        return (vals * float(self._value_scale())).astype(np.float32)

    @torch.no_grad()
    def select_actions_batch(
        self, obs_batch: np.ndarray, deterministic: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Batched inference over (E, N, obs_dim) -> (acts (E, N, 3), log_probs (E, N))."""
        obs_arr = np.asarray(obs_batch, dtype=np.float32)
        orig_shape = obs_arr.shape
        flat_obs = obs_arr.reshape(-1, self.obs_dim)
        t_obs = torch.as_tensor(flat_obs, dtype=torch.float32, device=self.device)
        raw_acts, lp = self.actor.sample_action(t_obs, deterministic=deterministic)
        raw_np = raw_acts.cpu().numpy().astype(np.float32).reshape(*orig_shape[:-1], 3)
        lp_np = lp.cpu().numpy().astype(np.float32).reshape(*orig_shape[:-1])
        return raw_np, lp_np

    @torch.no_grad()
    def select_actions(
        self, obs_dict: Dict[int, np.ndarray], deterministic: bool = False
    ) -> Tuple[Dict[int, np.ndarray], Dict[int, float]]:
        actions: Dict[int, np.ndarray] = {}
        log_probs: Dict[int, float] = {}
        obs_batch = np.stack([np.asarray(obs_dict[j], dtype=np.float32) for j in range(self.num_uavs)], axis=0)
        if obs_batch.shape[1] != self.obs_dim:
            raise ValueError(
                f"Observation dimension mismatch: model expects obs_dim={self.obs_dim}, got {obs_batch.shape[1]}."
            )
        t_obs = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.device)
        raw_acts, lp = self.actor.sample_action(t_obs, deterministic=deterministic)
        raw_np = raw_acts.cpu().numpy().astype(np.float32)
        lp_np = lp.cpu().numpy()

        for j in range(self.num_uavs):
            actions[j] = raw_np[j]
            log_probs[j] = float(lp_np[j])
        return actions, log_probs

    def update(self, buffer: Optional[RolloutBuffer] = None, kl_stop_threshold: Optional[float] = None) -> Dict[str, float]:
        buf = buffer if buffer is not None else self.buffer
        T = len(buf)
        if T == 0 or buf.advantages is None or buf.returns is None:
            return {
                "actor_loss": 0.0,
                "critic_loss": 0.0,
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "explained_variance": 0.0,
                "entropy": 0.0,
                "approx_kl": 0.0,
                "clip_fraction": 0.0,
                "actor_grad_norm": 0.0,
                "critic_grad_norm": 0.0,
            }

        obs_np = np.asarray(buf.obs, dtype=np.float32).reshape(-1, self.num_uavs, self.obs_dim)
        states_np = np.asarray(buf.states, dtype=np.float32).reshape(-1, self.state_dim)
        acts_np = np.asarray(buf.actions, dtype=np.float32).reshape(-1, self.num_uavs, 3)
        lp_np = np.asarray(buf.log_probs, dtype=np.float32).reshape(-1, self.num_uavs)
        mask_np = (
            np.asarray(buf.active_masks, dtype=np.float32).reshape(-1, self.num_uavs)
            if buf.active_masks
            else np.ones((obs_np.shape[0], self.num_uavs), dtype=np.float32)
        )
        N_steps = obs_np.shape[0]

        obs_t = torch.as_tensor(obs_np, device=self.device)
        states_t = torch.as_tensor(states_np, device=self.device)
        acts_t = torch.as_tensor(acts_np, device=self.device)
        old_lp_t = torch.as_tensor(lp_np, device=self.device)
        mask_t = torch.as_tensor(mask_np, device=self.device)

        adv_np = np.asarray(buf.advantages, dtype=np.float32).reshape(N_steps)
        ret_np = np.asarray(buf.returns, dtype=np.float32).reshape(N_steps)
        val_np = np.asarray(buf.values, dtype=np.float32).reshape(N_steps)

        var_y = float(np.var(ret_np))
        explained_var = 0.0 if var_y < 1e-8 else float(1.0 - np.var(ret_np - val_np) / var_y)

        if self.normalize_values:
            self.return_rms.update(ret_np)
            target_np = (ret_np / max(1e-3, self.return_rms.std)).astype(np.float32)
        else:
            target_np = ret_np

        if adv_np.size > 1:
            adv_norm = (adv_np - adv_np.mean()) / (adv_np.std() + 1e-8)
        else:
            adv_norm = adv_np

        adv_t = torch.as_tensor(adv_norm, dtype=torch.float32, device=self.device)
        ret_t = torch.as_tensor(target_np, dtype=torch.float32, device=self.device)

        mb_size = max(1, min(self.batch_size, N_steps))
        actor_acc = torch.zeros((), dtype=torch.float64, device=self.device)
        critic_acc = torch.zeros((), dtype=torch.float64, device=self.device)
        ent_acc = torch.zeros((), dtype=torch.float64, device=self.device)
        kl_acc = torch.zeros((), dtype=torch.float64, device=self.device)
        clip_acc = torch.zeros((), dtype=torch.float64, device=self.device)
        agn_acc = torch.zeros((), dtype=torch.float64, device=self.device)
        cgn_acc = torch.zeros((), dtype=torch.float64, device=self.device)
        n_updates = 0

        for _ in range(self.ppo_epochs):
            perm_t = torch.randperm(N_steps, device=self.device)
            ep_kl_acc = torch.zeros((), dtype=torch.float64, device=self.device)
            ep_batches = 0
            for start in range(0, N_steps, mb_size):
                idx_t = perm_t[start : start + mb_size]
                if idx_t.numel() == 0:
                    continue

                mb_obs = obs_t[idx_t].reshape(-1, self.obs_dim)
                mb_acts = acts_t[idx_t].reshape(-1, 3)
                mb_old_lp = old_lp_t[idx_t].reshape(-1)
                mb_mask = mask_t[idx_t].reshape(-1)
                m_sum = mb_mask.sum().clamp_min(1.0)
                mb_adv = adv_t[idx_t].unsqueeze(1).expand(-1, self.num_uavs).reshape(-1)

                new_lp, ent = self.actor.evaluate_actions(mb_obs, mb_acts)
                log_ratio = torch.clamp(new_lp - mb_old_lp, -20.0, 20.0)
                ratio = torch.exp(log_ratio)

                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * mb_adv
                policy_loss = -(torch.min(surr1, surr2) * mb_mask).sum() / m_sum
                entropy_mean = (ent * mb_mask).sum() / m_sum
                total_actor_loss = policy_loss - self.entropy_coef * entropy_mean

                self.actor_opt.zero_grad()
                total_actor_loss.backward()
                a_gnorm = nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                self.actor_opt.step()

                mb_states = states_t[idx_t]
                mb_returns = ret_t[idx_t]
                val_pred = self.critic(mb_states)
                critic_loss = 0.5 * ((val_pred - mb_returns) ** 2).mean() * self.value_loss_coef

                self.critic_opt.zero_grad()
                critic_loss.backward()
                c_gnorm = nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.critic_opt.step()

                with torch.no_grad():
                    mb_kl = (((ratio - 1.0) - log_ratio) * mb_mask).sum() / m_sum
                    mb_clip = (((ratio - 1.0).abs() > self.clip_epsilon).float() * mb_mask).sum() / m_sum
                    actor_acc += policy_loss.detach()
                    critic_acc += critic_loss.detach()
                    ent_acc += entropy_mean.detach()
                    kl_acc += mb_kl
                    ep_kl_acc += mb_kl
                    clip_acc += mb_clip
                    agn_acc += a_gnorm
                    cgn_acc += c_gnorm
                    n_updates += 1
                    ep_batches += 1

            if kl_stop_threshold is not None and ep_batches > 0:
                if float((ep_kl_acc / ep_batches).item()) > float(kl_stop_threshold):
                    break

        buf.clear()
        denom = float(max(1, n_updates))
        # Single device->CPU synchronization after all epochs complete
        stats_cpu = torch.stack([actor_acc, critic_acc, ent_acc, kl_acc, clip_acc, agn_acc, cgn_acc]).cpu().numpy() / denom
        return {
            "actor_loss": float(stats_cpu[0]),
            "critic_loss": float(stats_cpu[1]),
            "policy_loss": float(stats_cpu[0]),
            "value_loss": float(stats_cpu[1]),
            "explained_variance": explained_var,
            "entropy": float(stats_cpu[2]),
            "approx_kl": float(stats_cpu[3]),
            "clip_fraction": float(stats_cpu[4]),
            "actor_grad_norm": float(stats_cpu[5]),
            "critic_grad_norm": float(stats_cpu[6]),
        }

    def save_checkpoint(self, path: str, extra_metadata: Optional[Dict[str, Any]] = None) -> None:
        state = {
            "schema_version": NAV_SCHEMA_VERSION,
            "algorithm": self.algorithm_name,
            "policy_variant": self.policy_variant,
            "obs_dim": int(self.obs_dim),
            "state_dim": int(self.state_dim),
            "num_uavs": int(self.num_uavs),
            "hidden_dim": int(self.hidden_dim),
            "critic_hidden_dim": int(self.critic_hidden_dim),
            "action_dim": 3,
            "action_scale": float(self.action_scale),
            "has_path_context": bool(self.has_path_context),
            "sensing_radius": float(self.sensing_radius),
            "planner_type": self.planner_type,
            "region_size": float(self.region_size),
            "voxel_resolution": float(self.voxel_resolution),
            "v_max": float(self.v_max),
            "delta_t": float(self.delta_t),
            "d_safe": float(self.d_safe),
            "reach_tolerance": float(self.reach_tolerance),
            "normalize_values": bool(self.normalize_values),
            "bounded_gaussian": bool(self.bounded_gaussian),
            "use_layer_norm": bool(self.use_layer_norm),
            "reward_mode": self.reward_mode,
            "return_rms": self.return_rms.state_dict(),
            "actor_state_dict": self.actor.state_dict(),
            "critic_state_dict": self.critic.state_dict(),
            "actor_optimizer": self.actor_opt.state_dict(),
            "critic_optimizer": self.critic_opt.state_dict(),
            "extra_metadata": extra_metadata or {},
        }
        DeviceManager.safe_save_checkpoint(state, path)

    def load_checkpoint(
        self,
        path: str,
        actor_only: bool = False,
        strict_variant: bool = True,
        load_optimizers: bool = False,
    ) -> Dict[str, Any]:
        ckpt = DeviceManager.safe_load_checkpoint(path, self.device)
        if not isinstance(ckpt, dict):
            raise IncompatibleCheckpointError(f"Invalid checkpoint payload in '{path}'.")

        schema = ckpt.get("schema_version")
        if schema != NAV_SCHEMA_VERSION:
            raise IncompatibleCheckpointError(
                f"Checkpoint '{path}' has incompatible or legacy schema_version={schema!r} "
                f"(expected {NAV_SCHEMA_VERSION!r}). Legacy MEC/offloading checkpoints cannot be loaded."
            )

        algo = ckpt.get("algorithm")
        if algo != self.algorithm_name:
            raise IncompatibleCheckpointError(
                f"Checkpoint '{path}' is for algorithm={algo!r}, expected {self.algorithm_name!r}."
            )

        actor_sd = ckpt.get("actor_state_dict", {})
        if any("offload" in k for k in actor_sd.keys()):
            raise IncompatibleCheckpointError(
                f"Checkpoint '{path}' contains legacy MEC offloading weights and is incompatible "
                f"with the navigation-only architecture."
            )

        ckpt_obs_dim = ckpt.get("obs_dim")
        ckpt_state_dim = ckpt.get("state_dim")
        ckpt_num_uavs = ckpt.get("num_uavs")
        ckpt_hidden = ckpt.get("hidden_dim")
        ckpt_critic_hidden = ckpt.get("critic_hidden_dim", ckpt_hidden)
        ckpt_variant = ckpt.get("policy_variant")
        ckpt_path_ctx = ckpt.get("has_path_context")

        errors = []
        if ckpt_obs_dim != self.obs_dim:
            errors.append(f"obs_dim={ckpt_obs_dim} != expected {self.obs_dim}")
        if ckpt_num_uavs != self.num_uavs:
            errors.append(f"num_uavs={ckpt_num_uavs} != expected {self.num_uavs}")
        if ckpt_hidden != self.hidden_dim:
            errors.append(f"hidden_dim={ckpt_hidden} != expected {self.hidden_dim}")
        if ckpt_path_ctx is not None and bool(ckpt_path_ctx) != self.has_path_context:
            errors.append(f"has_path_context={ckpt_path_ctx} != expected {self.has_path_context}")
        if strict_variant and ckpt_variant != self.policy_variant:
            errors.append(f"policy_variant={ckpt_variant!r} != expected {self.policy_variant!r}")

        if "action_scale" in ckpt and abs(float(ckpt["action_scale"]) - self.action_scale) > 1e-4:
            errors.append(f"action_scale={ckpt['action_scale']} != expected {self.action_scale}")
        if "sensing_radius" in ckpt and abs(float(ckpt["sensing_radius"]) - self.sensing_radius) > 1e-3:
            errors.append(f"sensing_radius={ckpt['sensing_radius']} != expected {self.sensing_radius}")
        if strict_variant and "planner_type" in ckpt and str(ckpt["planner_type"]) != self.planner_type:
            errors.append(f"planner_type={ckpt['planner_type']!r} != expected {self.planner_type!r}")
        if strict_variant and self.has_path_context:
            if "region_size" in ckpt and abs(float(ckpt["region_size"]) - self.region_size) > 1e-3:
                errors.append(f"region_size={ckpt['region_size']} != expected {self.region_size}")
            if "voxel_resolution" in ckpt and abs(float(ckpt["voxel_resolution"]) - self.voxel_resolution) > 1e-3:
                errors.append(f"voxel_resolution={ckpt['voxel_resolution']} != expected {self.voxel_resolution}")
        if "v_max" in ckpt and abs(float(ckpt["v_max"]) - self.v_max) > 1e-3:
            errors.append(f"v_max={ckpt['v_max']} != expected {self.v_max}")
        if "delta_t" in ckpt and abs(float(ckpt["delta_t"]) - self.delta_t) > 1e-4:
            errors.append(f"delta_t={ckpt['delta_t']} != expected {self.delta_t}")
        if "d_safe" in ckpt and abs(float(ckpt["d_safe"]) - self.d_safe) > 1e-3:
            errors.append(f"d_safe={ckpt['d_safe']} != expected {self.d_safe}")
        if "reach_tolerance" in ckpt and abs(float(ckpt["reach_tolerance"]) - self.reach_tolerance) > 1e-3:
            errors.append(f"reach_tolerance={ckpt['reach_tolerance']} != expected {self.reach_tolerance}")
        if "bounded_gaussian" in ckpt and bool(ckpt["bounded_gaussian"]) != self.bounded_gaussian:
            errors.append(f"bounded_gaussian={ckpt['bounded_gaussian']} != expected {self.bounded_gaussian}")
        if "use_layer_norm" in ckpt and bool(ckpt["use_layer_norm"]) != self.use_layer_norm:
            errors.append(f"use_layer_norm={ckpt['use_layer_norm']} != expected {self.use_layer_norm}")

        if not actor_only:
            if ckpt_state_dim != self.state_dim:
                errors.append(f"state_dim={ckpt_state_dim} != expected {self.state_dim}")
            if ckpt_critic_hidden != self.critic_hidden_dim:
                errors.append(f"critic_hidden_dim={ckpt_critic_hidden} != expected {self.critic_hidden_dim}")

        if errors:
            raise IncompatibleCheckpointError(
                f"Incompatible checkpoint '{path}': " + "; ".join(errors)
            )

        self.actor.load_state_dict(actor_sd, strict=True)
        if not actor_only and "critic_state_dict" in ckpt:
            self.critic.load_state_dict(ckpt["critic_state_dict"], strict=True)
        if "normalize_values" in ckpt:
            self.normalize_values = bool(ckpt["normalize_values"])
        if "return_rms" in ckpt:
            self.return_rms.load_state_dict(ckpt["return_rms"])
        if load_optimizers and not actor_only:
            if "actor_optimizer" in ckpt:
                self.actor_opt.load_state_dict(ckpt["actor_optimizer"])
            if "critic_optimizer" in ckpt:
                self.critic_opt.load_state_dict(ckpt["critic_optimizer"])
        return ckpt
