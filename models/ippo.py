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
    """Multi-episode DTDE Rollout Buffer storing per-agent trajectories & values."""

    def __init__(self, obs_dim: int, num_uavs: int = 4):
        self.obs_dim = int(obs_dim)
        self.num_uavs = int(num_uavs)
        self.clear()

    def clear(self) -> None:
        self.obs: List[np.ndarray] = []
        self.actions: List[np.ndarray] = []
        self.log_probs: List[np.ndarray] = []
        self.rewards: List[np.ndarray] = []
        self.values: List[np.ndarray] = []
        self.active_masks: List[np.ndarray] = []
        self.dones: List[float] = []
        self.episode_ends: List[bool] = []
        self.terminateds: List[bool] = []
        self.boundary_next_vals: List[np.ndarray] = []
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

    def finish_episode(self, last_values_dict: Optional[Dict[int, float]] = None, terminated: bool = False) -> None:
        if not self.rewards:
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
        last_values: Optional[Dict[int, float]] = None,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ) -> None:
        T = len(self.rewards)
        if T == 0:
            self.advantages = np.zeros((0, self.num_uavs), dtype=np.float32)
            self.returns = np.zeros((0, self.num_uavs), dtype=np.float32)
            return

        adv = np.zeros((T, self.num_uavs), dtype=np.float32)
        gae = np.zeros((self.num_uavs,), dtype=np.float32)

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
                next_v = self.values[t + 1]
            delta = self.rewards[t] + gamma * next_v - self.values[t]
            gae = delta + gamma * gae_lambda * gae
            adv[t] = gae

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
        v_max: float = 15.0,
        delta_t: float = 1.0,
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
        device: str = "auto",
    ):
        self.device = DeviceManager.select_device(device)
        self.obs_dim = int(obs_dim)
        self.num_uavs = int(num_uavs)
        self.hidden_dim = int(hidden_dim)
        self.critic_hidden_dim = int(critic_hidden_dim if critic_hidden_dim is not None else hidden_dim)
        self.v_max = float(v_max)
        self.delta_t = float(delta_t)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.clip_epsilon = float(clip_epsilon)
        self.entropy_coef = float(entropy_coef)
        self.value_loss_coef = float(value_loss_coef)
        self.max_grad_norm = float(max_grad_norm)
        self.ppo_epochs = int(ppo_epochs)
        self.batch_size = int(batch_size)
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

    @torch.no_grad()
    def get_values(self, obs_dict: Dict[int, np.ndarray]) -> Dict[int, float]:
        obs_batch = np.stack([np.asarray(obs_dict[j], dtype=np.float32) for j in range(self.num_uavs)], axis=0)
        t_obs = torch.tensor(obs_batch, dtype=torch.float32, device=self.device)
        vals = self.critic(t_obs).cpu().numpy()
        return {j: float(vals[j]) for j in range(self.num_uavs)}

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
        t_obs = torch.tensor(obs_batch, dtype=torch.float32, device=self.device)
        raw_acts, lp = self.actor.sample_action(t_obs, deterministic=deterministic)
        raw_np = raw_acts.cpu().numpy().astype(np.float32)
        lp_np = lp.cpu().numpy()
        for j in range(self.num_uavs):
            actions[j] = raw_np[j]
            log_probs[j] = float(lp_np[j])
        return actions, log_probs

    def update(self, buffer: Optional[IPPORolloutBuffer] = None) -> Dict[str, float]:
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

        obs_t = torch.tensor(np.asarray(buf.obs, dtype=np.float32), device=self.device).reshape(-1, self.obs_dim)
        acts_t = torch.tensor(np.asarray(buf.actions, dtype=np.float32), device=self.device).reshape(-1, 3)
        old_lp_t = torch.tensor(np.asarray(buf.log_probs, dtype=np.float32), device=self.device).reshape(-1)
        mask_np = np.asarray(buf.active_masks, dtype=np.float32).reshape(-1) if buf.active_masks else np.ones(obs_t.shape[0], dtype=np.float32)
        mask_t = torch.tensor(mask_np, dtype=torch.float32, device=self.device)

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
        else:
            explained_var = 0.0
            adv_norm = adv_np

        adv_t = torch.tensor(adv_norm, dtype=torch.float32, device=self.device)
        ret_t = torch.tensor(ret_np, dtype=torch.float32, device=self.device)

        N_total = obs_t.shape[0]
        mb_size = max(1, min(self.batch_size, N_total))
        actor_losses, critic_losses, entropies, kls, clips, a_gnorms, c_gnorms = [], [], [], [], [], [], []

        for _ in range(self.ppo_epochs):
            perm = np.random.permutation(N_total)
            for start in range(0, N_total, mb_size):
                idx = torch.tensor(perm[start : start + mb_size], dtype=torch.long, device=self.device)
                mb_m = mask_t[idx]
                m_sum = mb_m.sum().clamp_min(1.0)
                new_lp, ent = self.actor.evaluate_actions(obs_t[idx], acts_t[idx])
                log_ratio = torch.clamp(new_lp - old_lp_t[idx], -20.0, 20.0)
                ratio = torch.exp(log_ratio)

                with torch.no_grad():
                    kls.append(float((((ratio - 1.0) - log_ratio) * mb_m).sum().item() / m_sum.item()))
                    clips.append(float((((ratio - 1.0).abs() > self.clip_epsilon).float() * mb_m).sum().item() / m_sum.item()))

                surr1 = ratio * adv_t[idx]
                surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * adv_t[idx]
                p_loss = -(torch.min(surr1, surr2) * mb_m).sum() / m_sum
                ent_mean = (ent * mb_m).sum() / m_sum
                total_a = p_loss - self.entropy_coef * ent_mean

                self.actor_opt.zero_grad()
                total_a.backward()
                a_gnorms.append(float(nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm).item()))
                self.actor_opt.step()

                val_pred = self.critic(obs_t[idx])
                c_loss = 0.5 * (((val_pred - ret_t[idx]) ** 2) * mb_m).sum() / m_sum * self.value_loss_coef
                self.critic_opt.zero_grad()
                c_loss.backward()
                c_gnorms.append(float(nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm).item()))
                self.critic_opt.step()

                actor_losses.append(float(p_loss.item()))
                critic_losses.append(float(c_loss.item()))
                entropies.append(float(ent_mean.item()))

        buf.clear()
        mean_a = float(np.mean(actor_losses)) if actor_losses else 0.0
        mean_c = float(np.mean(critic_losses)) if critic_losses else 0.0
        return {
            "actor_loss": mean_a,
            "critic_loss": mean_c,
            "policy_loss": mean_a,
            "value_loss": mean_c,
            "explained_variance": explained_var,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
            "approx_kl": float(np.mean(kls)) if kls else 0.0,
            "clip_fraction": float(np.mean(clips)) if clips else 0.0,
            "actor_grad_norm": float(np.mean(a_gnorms)) if a_gnorms else 0.0,
            "critic_grad_norm": float(np.mean(c_gnorms)) if c_gnorms else 0.0,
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
        if ckpt.get("obs_dim") != self.obs_dim or ckpt.get("num_uavs") != self.num_uavs or ckpt.get("hidden_dim") != self.hidden_dim:
            raise IncompatibleCheckpointError(
                f"Incompatible IPPO checkpoint '{path}': obs_dim={ckpt.get('obs_dim')}, "
                f"num_uavs={ckpt.get('num_uavs')}, hidden_dim={ckpt.get('hidden_dim')}."
            )
        self.actor.load_state_dict(ckpt["actor_state_dict"], strict=True)
        if not actor_only and "critic_state_dict" in ckpt:
            self.critic.load_state_dict(ckpt["critic_state_dict"], strict=True)
        return ckpt
