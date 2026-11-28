"""Navigation-Only CPPO (Centralized PPO / CTCE Upper-Bound Baseline).

Centralized policy mapping full global fleet state `s_t` -> simultaneous joint 3D
continuous displacements for all N UAVs (`(N, 3)`). Completely programmatic
`state_dim` and `num_uavs` (zero hardcoded dimensions, zero MEC heads).
"""

import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal

from env.observation_builder import NAV_SCHEMA_VERSION
from models.mappo import CriticNetwork, IncompatibleCheckpointError, _orthogonal_init
from utils.device import DeviceManager


class CPPOActor(nn.Module):
    """Centralized Gaussian policy outputting simultaneous 3D actions for all N UAVs."""

    def __init__(
        self,
        state_dim: int,
        num_uavs: int = 4,
        hidden_dim: int = 128,
        v_max: float = 15.0,
        delta_t: float = 1.0,
        action_scale: Optional[float] = None,
    ):
        super().__init__()
        self.state_dim = int(state_dim)
        self.num_uavs = int(num_uavs)
        self.hidden_dim = int(hidden_dim)
        self.action_scale = float(action_scale if action_scale is not None else (float(v_max) * float(delta_t)))

        self.backbone = nn.Sequential(
            nn.Linear(self.state_dim, self.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.Tanh(),
        )
        self.move_mean_head = nn.Linear(self.hidden_dim, self.num_uavs * 3)
        self.move_log_std = nn.Parameter(torch.full((self.num_uavs, 3), -0.5))

        for m in self.backbone:
            _orthogonal_init(m, gain=math.sqrt(2.0))
        _orthogonal_init(self.move_mean_head, gain=0.01)

    def forward(self, global_state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.backbone(global_state)
        batch_sz = feat.shape[0]
        mean = torch.tanh(self.move_mean_head(feat)).reshape(batch_sz, self.num_uavs, 3) * self.action_scale
        log_std = torch.clamp(self.move_log_std, -4.0, 0.5).unsqueeze(0).expand_as(mean)
        return mean, torch.exp(log_std)

    def sample_actions(
        self, global_state: torch.Tensor, deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mean, std = self.forward(global_state)
        dist = Normal(mean, std)
        acts = mean if deterministic else dist.sample()
        log_prob = dist.log_prob(acts).sum(dim=(1, 2))
        return acts, log_prob

    def evaluate_actions(
        self, global_state: torch.Tensor, raw_actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mean, std = self.forward(global_state)
        dist = Normal(mean, std)
        log_prob = dist.log_prob(raw_actions).sum(dim=(1, 2))
        entropy = dist.entropy().sum(dim=(1, 2))
        return log_prob, entropy


class CPPORolloutBuffer:
    """Multi-episode CTCE Rollout Buffer with exact per-episode GAE boundaries."""

    def __init__(self, state_dim: int, num_uavs: int = 4):
        self.state_dim = int(state_dim)
        self.num_uavs = int(num_uavs)
        self.clear()

    def clear(self) -> None:
        self.states: List[np.ndarray] = []
        self.actions: List[np.ndarray] = []
        self.log_probs: List[float] = []
        self.rewards: List[float] = []
        self.dones: List[float] = []
        self.values: List[float] = []
        self.episode_ends: List[bool] = []
        self.terminateds: List[bool] = []
        self.boundary_next_vals: List[float] = []
        self.advantages: Optional[np.ndarray] = None
        self.returns: Optional[np.ndarray] = None

    def __len__(self) -> int:
        return len(self.rewards)

    def add(
        self,
        state: np.ndarray,
        actions_arr: np.ndarray,
        log_prob: float,
        reward: float,
        done: bool,
        value: float,
        terminated: Optional[bool] = None,
        next_value: float = 0.0,
    ) -> None:
        is_end = bool(done)
        is_term = bool(done) if terminated is None else bool(terminated)
        self.states.append(np.asarray(state, dtype=np.float32))
        self.actions.append(np.asarray(actions_arr, dtype=np.float32))
        self.log_probs.append(float(log_prob))
        self.rewards.append(float(reward))
        self.dones.append(1.0 if done else 0.0)
        self.values.append(float(value))
        self.episode_ends.append(is_end)
        self.terminateds.append(is_term)
        self.boundary_next_vals.append(0.0 if (is_end and is_term) else (float(next_value) if is_end else 0.0))

    def finish_episode(self, last_value: float = 0.0, terminated: bool = False) -> None:
        if not self.rewards:
            return
        self.episode_ends[-1] = True
        self.terminateds[-1] = bool(terminated)
        self.boundary_next_vals[-1] = 0.0 if terminated else float(last_value)

    def compute_returns_and_advantages(
        self, last_value: float = 0.0, gamma: float = 0.99, gae_lambda: float = 0.95
    ) -> None:
        T = len(self.rewards)
        if T == 0:
            self.advantages = np.zeros(0, dtype=np.float32)
            self.returns = np.zeros(0, dtype=np.float32)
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

        self.advantages = adv
        self.returns = (adv + np.asarray(self.values, dtype=np.float32)).astype(np.float32)


class CPPOAgent:
    """Centralized PPO (CTCE) Agent for Navigation-Only Upper-Bound Benchmarking."""

    algorithm_name = "cppo"

    def __init__(
        self,
        state_dim: int,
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
        self.state_dim = int(state_dim)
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

        self.actor = CPPOActor(self.state_dim, self.num_uavs, self.hidden_dim, self.v_max, self.delta_t).to(self.device)
        self.action_scale = float(self.actor.action_scale)
        self.critic = CriticNetwork(self.state_dim, self.critic_hidden_dim).to(self.device)

        self.actor_opt = optim.Adam(self.actor.parameters(), lr=actor_lr, eps=1e-5)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=critic_lr, eps=1e-5)
        self.buffer = CPPORolloutBuffer(self.state_dim, self.num_uavs)

    @torch.no_grad()
    def get_value(self, state: np.ndarray) -> float:
        t_st = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        return float(self.critic(t_st).squeeze(0).item())

    @torch.no_grad()
    def select_actions(
        self, global_state: np.ndarray, deterministic: bool = False
    ) -> Tuple[Dict[int, np.ndarray], np.ndarray, float]:
        st_arr = np.asarray(global_state, dtype=np.float32)
        if st_arr.shape[0] != self.state_dim:
            raise ValueError(f"CPPO state_dim mismatch: expected {self.state_dim}, got {st_arr.shape[0]}.")
        t_st = torch.tensor(st_arr, dtype=torch.float32, device=self.device).unsqueeze(0)
        acts, lp = self.actor.sample_actions(t_st, deterministic=deterministic)
        acts_np = acts.squeeze(0).cpu().numpy().astype(np.float32)
        actions = {j: acts_np[j] for j in range(self.num_uavs)}
        return actions, acts_np, float(lp.item())

    def update(self, buffer: Optional[CPPORolloutBuffer] = None) -> Dict[str, float]:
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

        st_t = torch.tensor(np.asarray(buf.states, dtype=np.float32), device=self.device)
        acts_t = torch.tensor(np.asarray(buf.actions, dtype=np.float32), device=self.device)
        old_lp_t = torch.tensor(np.asarray(buf.log_probs, dtype=np.float32), device=self.device)

        adv_np = np.asarray(buf.advantages, dtype=np.float32)
        ret_np = np.asarray(buf.returns, dtype=np.float32)
        val_np = np.asarray(buf.values, dtype=np.float32)
        var_y = float(np.var(ret_np))
        explained_var = 0.0 if var_y < 1e-8 else float(1.0 - np.var(ret_np - val_np) / var_y)

        if adv_np.size > 1:
            adv_norm = (adv_np - adv_np.mean()) / (adv_np.std() + 1e-8)
        else:
            adv_norm = adv_np

        adv_t = torch.tensor(adv_norm, dtype=torch.float32, device=self.device)
        ret_t = torch.tensor(ret_np, dtype=torch.float32, device=self.device)

        mb_size = max(1, min(self.batch_size, T))
        actor_losses, critic_losses, entropies, kls, clips, a_gnorms, c_gnorms = [], [], [], [], [], [], []

        for _ in range(self.ppo_epochs):
            perm = np.random.permutation(T)
            for start in range(0, T, mb_size):
                idx = torch.tensor(perm[start : start + mb_size], dtype=torch.long, device=self.device)
                new_lp, ent = self.actor.evaluate_actions(st_t[idx], acts_t[idx])
                log_ratio = torch.clamp(new_lp - old_lp_t[idx], -20.0, 20.0)
                ratio = torch.exp(log_ratio)

                with torch.no_grad():
                    kls.append(float(((ratio - 1.0) - log_ratio).mean().item()))
                    clips.append(float(((ratio - 1.0).abs() > self.clip_epsilon).float().mean().item()))

                surr1 = ratio * adv_t[idx]
                surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * adv_t[idx]
                p_loss = -torch.min(surr1, surr2).mean()
                total_a = p_loss - self.entropy_coef * ent.mean()

                self.actor_opt.zero_grad()
                total_a.backward()
                a_gnorms.append(float(nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm).item()))
                self.actor_opt.step()

                val_pred = self.critic(st_t[idx])
                c_loss = 0.5 * ((val_pred - ret_t[idx]) ** 2).mean() * self.value_loss_coef
                self.critic_opt.zero_grad()
                c_loss.backward()
                c_gnorms.append(float(nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm).item()))
                self.critic_opt.step()

                actor_losses.append(float(p_loss.item()))
                critic_losses.append(float(c_loss.item()))
                entropies.append(float(ent.mean().item()))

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
        if ckpt.get("state_dim") != self.state_dim or ckpt.get("num_uavs") != self.num_uavs or ckpt.get("hidden_dim") != self.hidden_dim:
            raise IncompatibleCheckpointError(
                f"Incompatible CPPO checkpoint '{path}': state_dim={ckpt.get('state_dim')}, "
                f"num_uavs={ckpt.get('num_uavs')}, hidden_dim={ckpt.get('hidden_dim')}."
            )
        self.actor.load_state_dict(ckpt["actor_state_dict"], strict=True)
        if not actor_only and "critic_state_dict" in ckpt:
            self.critic.load_state_dict(ckpt["critic_state_dict"], strict=True)
        return ckpt
