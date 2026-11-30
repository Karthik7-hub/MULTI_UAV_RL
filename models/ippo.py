"""Navigation-Only IPPO (Independent PPO / DTDE) Implementation.

Decentralized training and decentralized execution baseline using the exact same
continuous 3D Gaussian `ActorNetwork` as MAPPO, paired with a `LocalCriticNetwork`
that observes ONLY agent j's local observation vector (no centralized global state).
Supports multi-episode per-agent GAE and strict checkpoint compatibility checks.
"""

import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from env.observation_builder import NAV_SCHEMA_VERSION
from models.mappo import (
    ActorNetwork,
    IncompatibleCheckpointError,
    RunningMeanStd,
    _orthogonal_init,
)
from utils.device import DeviceManager


class LocalCriticNetwork(nn.Module):
    """Independent Critic evaluating only UAV j's local observation vector."""

    def __init__(self, obs_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.hidden_dim = int(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(self.obs_dim, self.hidden_dim),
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

    def forward(self, local_obs: torch.Tensor) -> torch.Tensor:
        return self.net(local_obs).squeeze(-1)


class IPPORolloutBuffer:
    """Multi-episode & Vectorized Multi-Env DTDE Rollout Buffer storing per-agent trajectories."""

    def __init__(self, obs_dim: int, num_uavs: int = 4, num_envs: int = 1):
        self.obs_dim = int(obs_dim)
        self.num_uavs = int(num_uavs)
        self.num_envs = int(num_envs)
        self.clear()

    def clear(self) -> None:
        self.obs: List[np.ndarray] = []
        self.actions: List[np.ndarray] = []
        self.log_probs: List[np.ndarray] = []
        self.rewards: List[np.ndarray] = []
        self.values: List[np.ndarray] = []
        self.active_masks: List[np.ndarray] = []
        self.dones: List[Any] = []
        self.episode_ends: List[Any] = []
        self.terminateds: List[Any] = []
        self.boundary_next_vals: List[np.ndarray] = []
        self.is_batch_mode: bool = False
        self.advantages: Optional[np.ndarray] = None
        self.returns: Optional[np.ndarray] = None

    def __len__(self) -> int:
        return len(self.rewards)

    def add(
        self,
        obs_dict: Dict[int, np.ndarray],
        actions_dict: Dict[int, np.ndarray],
        log_probs_dict: Dict[int, float],
        rewards_dict: Any,
        done: bool,
        values_dict: Dict[int, float],
        terminated: Optional[bool] = None,
        next_values_dict: Optional[Dict[int, float]] = None,
        active_mask_dict: Optional[Dict[int, bool]] = None,
    ) -> None:
        obs_arr = np.stack([np.asarray(obs_dict[j], dtype=np.float32) for j in range(self.num_uavs)], axis=0)
        act_arr = np.stack([np.asarray(actions_dict[j], dtype=np.float32) for j in range(self.num_uavs)], axis=0)
        lp_arr = np.array([float(log_probs_dict[j]) for j in range(self.num_uavs)], dtype=np.float32)
        val_arr = np.array([float(values_dict[j]) for j in range(self.num_uavs)], dtype=np.float32)
        if active_mask_dict is not None:
            mask_arr = np.array([0.0 if bool(active_mask_dict.get(j, False)) else 1.0 for j in range(self.num_uavs)], dtype=np.float32)
        else:
            mask_arr = np.ones((self.num_uavs,), dtype=np.float32)

        if isinstance(rewards_dict, dict):
            rew_arr = np.array([float(rewards_dict[j]) for j in range(self.num_uavs)], dtype=np.float32)
        else:
            rew_arr = np.full((self.num_uavs,), float(rewards_dict) / max(1, self.num_uavs), dtype=np.float32)

        is_end = bool(done)
        is_term = bool(done) if terminated is None else bool(terminated)
        if next_values_dict is not None and is_end and not is_term:
            next_arr = np.array([float(next_values_dict[j]) for j in range(self.num_uavs)], dtype=np.float32)
        else:
            next_arr = np.zeros((self.num_uavs,), dtype=np.float32)

        self.obs.append(obs_arr)
        self.actions.append(act_arr)
        self.log_probs.append(lp_arr)
        self.rewards.append(rew_arr)
        self.values.append(val_arr)
        self.active_masks.append(mask_arr)
        self.dones.append(1.0 if done else 0.0)
        self.episode_ends.append(is_end)
        self.terminateds.append(is_term)
        self.boundary_next_vals.append(next_arr)

    def add_batch(
        self,
        obs_arr: np.ndarray,
        acts_arr: np.ndarray,
        lp_arr: np.ndarray,
        rew_arr: np.ndarray,
        dones_arr: np.ndarray,
        val_arr: np.ndarray,
        terms_arr: np.ndarray,
        next_vals_arr: np.ndarray,
        active_mask_arr: Optional[np.ndarray] = None,
    ) -> None:
        """Stores one vectorized transition across E parallel environments: (E, N, ...)."""
        self.is_batch_mode = True
        self.num_envs = int(obs_arr.shape[0])
        self.obs.append(np.asarray(obs_arr, dtype=np.float32))
        self.actions.append(np.asarray(acts_arr, dtype=np.float32))
        self.log_probs.append(np.asarray(lp_arr, dtype=np.float32))
        self.rewards.append(np.asarray(rew_arr, dtype=np.float32))
        self.values.append(np.asarray(val_arr, dtype=np.float32))
        self.active_masks.append(
            np.asarray(active_mask_arr, dtype=np.float32)
            if active_mask_arr is not None
            else np.ones((self.num_envs, self.num_uavs), dtype=np.float32)
        )
        self.dones.append(np.asarray(dones_arr, dtype=np.float32))
        self.episode_ends.append(np.asarray(dones_arr, dtype=bool))
        self.terminateds.append(np.asarray(terms_arr, dtype=bool))
        self.boundary_next_vals.append(np.asarray(next_vals_arr, dtype=np.float32))

    def finish_episode(self, last_values_dict: Any = None, terminated: bool = False) -> None:
        if not self.rewards:
            return
        if self.is_batch_mode:
            self.episode_ends[-1] = np.ones((self.num_envs,), dtype=bool)
            self.terminateds[-1] = np.full((self.num_envs,), bool(terminated), dtype=bool)
            if terminated or last_values_dict is None:
                self.boundary_next_vals[-1] = np.zeros((self.num_envs, self.num_uavs), dtype=np.float32)
            else:
                self.boundary_next_vals[-1] = np.asarray(last_values_dict, dtype=np.float32).reshape(self.num_envs, self.num_uavs)
            return
        self.episode_ends[-1] = True
        self.terminateds[-1] = bool(terminated)
        if terminated or last_values_dict is None:
            self.boundary_next_vals[-1] = np.zeros((self.num_uavs,), dtype=np.float32)
        else:
            self.boundary_next_vals[-1] = np.array(
                [float(last_values_dict[j]) for j in range(self.num_uavs)], dtype=np.float32
            )

    def compute_returns_and_advantages(
        self,
        last_values: Any = None,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ) -> None:
        T = len(self.rewards)
        if T == 0:
            self.advantages = np.zeros((0, self.num_uavs), dtype=np.float32)
            self.returns = np.zeros((0, self.num_uavs), dtype=np.float32)
            return

        if self.is_batch_mode:
            E, N = self.num_envs, self.num_uavs
            rews = np.asarray(self.rewards, dtype=np.float32)        # (T, E, N)
            vals = np.asarray(self.values, dtype=np.float32)         # (T, E, N)
            masks = (
                np.asarray(self.active_masks, dtype=np.float32)
                if self.active_masks
                else np.ones((T, E, N), dtype=np.float32)
            )
            ends = np.asarray(self.episode_ends, dtype=bool).copy()  # (T, E)
            terms = np.asarray(self.terminateds, dtype=bool).copy()  # (T, E)
            bnv = np.asarray(self.boundary_next_vals, dtype=np.float32).copy()  # (T, E, N)

            lv = np.zeros((E, N), dtype=np.float32) if last_values is None else np.asarray(last_values, dtype=np.float32).reshape(E, N)
            for e in range(E):
                if not ends[-1, e]:
                    ends[-1, e] = True
                    terms[-1, e] = False
                    bnv[-1, e] = lv[e]

            adv = np.zeros((T, E, N), dtype=np.float32)
            gae = np.zeros((E, N), dtype=np.float32)
            for t in reversed(range(T)):
                end_t = ends[t][:, None]      # (E, 1)
                term_t = terms[t][:, None]    # (E, 1)
                active_next = (masks[t + 1] > 0.5) if (t + 1 < T) else np.ones((E, N), dtype=bool)
                absorbed_next = (~end_t) & (~active_next) & (masks[t] > 0.5)
                gae = np.where(end_t | absorbed_next, 0.0, gae)
                term_nv = np.where(term_t, 0.0, bnv[t])
                next_raw = vals[t + 1] if t + 1 < T else term_nv
                next_v = np.where(end_t, term_nv, np.where(absorbed_next, 0.0, next_raw))
                delta = rews[t] + gamma * next_v - vals[t]
                gae = delta + gamma * gae_lambda * gae
                adv[t] = gae * masks[t]

            self.advantages = adv
            self.returns = (adv + vals).astype(np.float32)
            return

        adv = np.zeros((T, self.num_uavs), dtype=np.float32)
        gae = np.zeros((self.num_uavs,), dtype=np.float32)
        masks_s = (
            np.asarray(self.active_masks, dtype=np.float32)
            if self.active_masks
            else np.ones((T, self.num_uavs), dtype=np.float32)
        )

        end_flags = list(self.episode_ends)
        term_flags = list(self.terminateds)
        next_vals = list(self.boundary_next_vals)
        if not end_flags[-1]:
            end_flags[-1] = True
            term_flags[-1] = False
            if last_values is not None:
                next_vals[-1] = np.array([float(last_values[j]) for j in range(self.num_uavs)], dtype=np.float32)

        for t in reversed(range(T)):
            if end_flags[t]:
                gae = np.zeros((self.num_uavs,), dtype=np.float32)
                next_v = np.zeros((self.num_uavs,), dtype=np.float32) if term_flags[t] else next_vals[t]
            else:
                active_next = (masks_s[t + 1] > 0.5) if (t + 1 < T) else np.ones((self.num_uavs,), dtype=bool)
                absorbed_next = (~active_next) & (masks_s[t] > 0.5)
                gae = np.where(absorbed_next, 0.0, gae)
                next_v = np.where(absorbed_next, 0.0, self.values[t + 1])
            delta = self.rewards[t] + gamma * next_v - self.values[t]
            gae = delta + gamma * gae_lambda * gae
            adv[t] = gae * masks_s[t]

        values_arr = np.asarray(self.values, dtype=np.float32)
        self.advantages = adv
        self.returns = (adv + values_arr).astype(np.float32)


class IPPOAgent:
    """Independent PPO (DTDE) Agent for Navigation-Only Multi-UAV Baseline."""

    algorithm_name = "ippo"

    def __init__(
        self,
        obs_dim: int,
        num_uavs: int = 4,
        hidden_dim: int = 128,
        critic_hidden_dim: Optional[int] = None,
        v_max: float = 5.0,
        delta_t: float = 0.5,
        d_safe: float = 5.0,
        reach_tolerance: float = 2.0,
        sensing_radius: float = 25.0,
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
        normalize_values: bool = False,
        device: str = "auto",
    ):
        self.device = DeviceManager.select_device(device)
        self.obs_dim = int(obs_dim)
        self.num_uavs = int(num_uavs)
        self.hidden_dim = int(hidden_dim)
        self.critic_hidden_dim = int(critic_hidden_dim if critic_hidden_dim is not None else hidden_dim)
        self.v_max = float(v_max)
        self.delta_t = float(delta_t)
        self.d_safe = float(d_safe)
        self.reach_tolerance = float(reach_tolerance)
        self.sensing_radius = float(sensing_radius)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.clip_epsilon = float(clip_epsilon)
        self.entropy_coef = float(entropy_coef)
        self.value_loss_coef = float(value_loss_coef)
        self.max_grad_norm = float(max_grad_norm)
        self.ppo_epochs = int(ppo_epochs)
        self.batch_size = int(batch_size)
        self.normalize_values = bool(normalize_values)
        self.return_rms = RunningMeanStd()
        self.policy_variant = "pure"
        self.has_path_context = False

        self.actor = ActorNetwork(
            obs_dim=self.obs_dim,
            hidden_dim=self.hidden_dim,
            v_max=self.v_max,
            delta_t=self.delta_t,
            policy_variant="pure",
        ).to(self.device)
        self.action_scale = float(self.actor.action_scale)
        self.critic = LocalCriticNetwork(
            obs_dim=self.obs_dim,
            hidden_dim=self.critic_hidden_dim,
        ).to(self.device)

        self.actor_opt = optim.Adam(self.actor.parameters(), lr=actor_lr, eps=1e-5)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=critic_lr, eps=1e-5)
        self.buffer = IPPORolloutBuffer(self.obs_dim, self.num_uavs)

    def _value_scale(self) -> float:
        return max(1e-3, float(self.return_rms.std)) if self.normalize_values else 1.0

    @torch.no_grad()
    def get_values(self, obs_dict: Dict[int, np.ndarray]) -> Dict[int, float]:
        obs_batch = np.stack([np.asarray(obs_dict[j], dtype=np.float32) for j in range(self.num_uavs)], axis=0)
        t_obs = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.device)
        vals = self.critic(t_obs).cpu().numpy() * self._value_scale()
        return {j: float(vals[j]) for j in range(self.num_uavs)}

    @torch.no_grad()
    def get_values_batch(self, obs_batch: np.ndarray) -> np.ndarray:
        obs_arr = np.asarray(obs_batch, dtype=np.float32)
        orig_shape = obs_arr.shape
        t_obs = torch.as_tensor(obs_arr.reshape(-1, self.obs_dim), dtype=torch.float32, device=self.device)
        return (self.critic(t_obs).cpu().numpy().astype(np.float32) * float(self._value_scale())).reshape(*orig_shape[:-1])

    @torch.no_grad()
    def select_actions_batch(
        self, obs_batch: np.ndarray, deterministic: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        obs_arr = np.asarray(obs_batch, dtype=np.float32)
        orig_shape = obs_arr.shape
        t_obs = torch.as_tensor(obs_arr.reshape(-1, self.obs_dim), dtype=torch.float32, device=self.device)
        raw_acts, lp = self.actor.sample_action(t_obs, deterministic=deterministic)
        return (
            raw_acts.cpu().numpy().astype(np.float32).reshape(*orig_shape[:-1], 3),
            lp.cpu().numpy().astype(np.float32).reshape(*orig_shape[:-1]),
        )

    @torch.no_grad()
    def select_actions(
        self, obs_dict: Dict[int, np.ndarray], deterministic: bool = False
    ) -> Tuple[Dict[int, np.ndarray], Dict[int, float]]:
        actions: Dict[int, np.ndarray] = {}
        log_probs: Dict[int, float] = {}
        obs_batch = np.stack([np.asarray(obs_dict[j], dtype=np.float32) for j in range(self.num_uavs)], axis=0)
        if obs_batch.shape[1] != self.obs_dim:
            raise ValueError(
                f"Observation dimension mismatch: IPPO expects obs_dim={self.obs_dim}, got {obs_batch.shape[1]}."
            )
        t_obs = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.device)
        raw_acts, lp = self.actor.sample_action(t_obs, deterministic=deterministic)
        raw_np = raw_acts.cpu().numpy().astype(np.float32)
        lp_np = lp.cpu().numpy()
        for j in range(self.num_uavs):
            actions[j] = raw_np[j]
            log_probs[j] = float(lp_np[j])
        return actions, log_probs

    def update(self, buffer: Optional[IPPORolloutBuffer] = None, kl_stop_threshold: Optional[float] = None) -> Dict[str, float]:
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

        obs_t = torch.as_tensor(np.asarray(buf.obs, dtype=np.float32).reshape(-1, self.obs_dim), device=self.device)
        acts_t = torch.as_tensor(np.asarray(buf.actions, dtype=np.float32).reshape(-1, 3), device=self.device)
        old_lp_t = torch.as_tensor(np.asarray(buf.log_probs, dtype=np.float32).reshape(-1), device=self.device)
        mask_np = np.asarray(buf.active_masks, dtype=np.float32).reshape(-1) if buf.active_masks else np.ones(obs_t.shape[0], dtype=np.float32)
        mask_t = torch.as_tensor(mask_np, dtype=torch.float32, device=self.device)

        adv_np = np.asarray(buf.advantages, dtype=np.float32).reshape(-1)
        ret_np = np.asarray(buf.returns, dtype=np.float32).reshape(-1)
        val_np = np.asarray(buf.values, dtype=np.float32).reshape(-1)
        active_idx = mask_np > 0.5
        if np.any(active_idx):
            var_y = float(np.var(ret_np[active_idx]))
            explained_var = 0.0 if var_y < 1e-8 else float(1.0 - np.var(ret_np[active_idx] - val_np[active_idx]) / var_y)
            act_adv = adv_np[active_idx]
            adv_mean = float(act_adv.mean())
            adv_std = float(act_adv.std()) + 1e-8
            adv_norm = ((adv_np - adv_mean) / adv_std).astype(np.float32)
            if self.normalize_values:
                self.return_rms.update(ret_np[active_idx])
                target_np = (ret_np / max(1e-3, self.return_rms.std)).astype(np.float32)
            else:
                target_np = ret_np
        else:
            explained_var = 0.0
            adv_norm = adv_np
            target_np = ret_np

        adv_t = torch.as_tensor(adv_norm, dtype=torch.float32, device=self.device)
        ret_t = torch.as_tensor(target_np, dtype=torch.float32, device=self.device)

        N_total = obs_t.shape[0]
        # Match per-agent batch granularity to MAPPO (batch_size * num_uavs agent transitions per mini-batch)
        mb_size = max(1, min(self.batch_size * self.num_uavs, N_total))
        actor_acc = torch.zeros((), dtype=torch.float64, device=self.device)
        critic_acc = torch.zeros((), dtype=torch.float64, device=self.device)
        ent_acc = torch.zeros((), dtype=torch.float64, device=self.device)
        kl_acc = torch.zeros((), dtype=torch.float64, device=self.device)
        clip_acc = torch.zeros((), dtype=torch.float64, device=self.device)
        agn_acc = torch.zeros((), dtype=torch.float64, device=self.device)
        cgn_acc = torch.zeros((), dtype=torch.float64, device=self.device)
        n_updates = 0

        for _ in range(self.ppo_epochs):
            perm_t = torch.randperm(N_total, device=self.device)
            ep_kl_acc = torch.zeros((), dtype=torch.float64, device=self.device)
            ep_batches = 0
            for start in range(0, N_total, mb_size):
                idx = perm_t[start : start + mb_size]
                if idx.numel() == 0:
                    continue
                mb_m = mask_t[idx]
                m_sum = mb_m.sum().clamp_min(1.0)
                new_lp, ent = self.actor.evaluate_actions(obs_t[idx], acts_t[idx])
                log_ratio = torch.clamp(new_lp - old_lp_t[idx], -20.0, 20.0)
                ratio = torch.exp(log_ratio)

                surr1 = ratio * adv_t[idx]
                surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * adv_t[idx]
                p_loss = -(torch.min(surr1, surr2) * mb_m).sum() / m_sum
                ent_mean = (ent * mb_m).sum() / m_sum
                total_a = p_loss - self.entropy_coef * ent_mean

                self.actor_opt.zero_grad()
                total_a.backward()
                a_gn = nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                self.actor_opt.step()

                val_pred = self.critic(obs_t[idx])
                c_loss = 0.5 * (((val_pred - ret_t[idx]) ** 2) * mb_m).sum() / m_sum * self.value_loss_coef
                self.critic_opt.zero_grad()
                c_loss.backward()
                c_gn = nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.critic_opt.step()

                with torch.no_grad():
                    mb_kl = (((ratio - 1.0) - log_ratio) * mb_m).sum() / m_sum
                    mb_clip = (((ratio - 1.0).abs() > self.clip_epsilon).float() * mb_m).sum() / m_sum
                    actor_acc += p_loss.detach()
                    critic_acc += c_loss.detach()
                    ent_acc += ent_mean.detach()
                    kl_acc += mb_kl
                    ep_kl_acc += mb_kl
                    clip_acc += mb_clip
                    agn_acc += a_gn
                    cgn_acc += c_gn
                    n_updates += 1
                    ep_batches += 1

            if kl_stop_threshold is not None and ep_batches > 0:
                if float((ep_kl_acc / ep_batches).item()) > float(kl_stop_threshold):
                    break

        buf.clear()
        denom = float(max(1, n_updates))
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
        DeviceManager.safe_save_checkpoint(
            {
                "schema_version": NAV_SCHEMA_VERSION,
                "algorithm": self.algorithm_name,
                "policy_variant": self.policy_variant,
                "obs_dim": int(self.obs_dim),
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
                "normalize_values": bool(self.normalize_values),
                "return_rms": self.return_rms.state_dict(),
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
            raise IncompatibleCheckpointError(f"Incompatible IPPO checkpoint '{path}': " + "; ".join(errors))
        self.actor.load_state_dict(ckpt["actor_state_dict"], strict=True)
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
