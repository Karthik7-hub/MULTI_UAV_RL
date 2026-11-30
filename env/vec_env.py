"""Vectorized & Windows-Safe Parallel Environments for Navigation-Only 4-UAV MARL.

Implements:
- `SyncVectorNavEnv`: In-process synchronous vectorized collection over E independent envs.
- `SubprocVectorNavEnv`: Persistent Windows-safe `spawn` multiprocessing workers
  (zero process churn across episodes, single-threaded BLAS/Torch per worker to prevent
  CPU thread oversubscription, automatic reset on episode boundaries while preserving
  exact terminal obs/states for truncation bootstrapping).
- `make_vec_env`: Unified factory selecting `sync` or `subproc` cleanly.
"""

import copy
import multiprocessing as mp
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from config import MasterConfig
from env.astar_guided_env import AStarGuidedEnv
from env.multi_uav_env import MultiUAVEnv


def _build_single_env(
    cfg: MasterConfig,
    policy_variant: str,
    lightweight_telemetry: bool = True,
    build_state: bool = True,
) -> MultiUAVEnv:
    if policy_variant in ("hpa_residual", "astar_residual"):
        ptype = "hpa" if policy_variant == "hpa_residual" else "astar"
        return AStarGuidedEnv(
            cfg=copy.deepcopy(cfg),
            planner_type=ptype,
            lightweight_telemetry=lightweight_telemetry,
            build_state=build_state,
        )
    return MultiUAVEnv(
        cfg=copy.deepcopy(cfg),
        has_path_context=False,
        lightweight_telemetry=lightweight_telemetry,
        build_state=build_state,
    )


def _compose_residual_apf_arr(
    env: MultiUAVEnv,
    raw_arr: np.ndarray,
    apf_nav: Optional[Any],
    residual_weight: float,
) -> Dict[int, np.ndarray]:
    if apf_nav is None:
        return {j: raw_arr[j] for j in range(env.num_uavs)}
    v_max = max(1e-6, float(env.cfg.physics.v_max))
    peer_positions = {k: env.positions[k] for k in range(env.num_uavs)}
    out: Dict[int, np.ndarray] = {}
    for j in range(env.num_uavs):
        f_net, _ = apf_nav.compute_force(j, env.positions[j], env.stations[j], peer_positions)
        f_norm = float(np.linalg.norm(f_net))
        base_act = ((f_net / f_norm) * min(1.0, f_norm / v_max)) if f_norm > 1e-4 else np.zeros(3, dtype=np.float32)
        comb = (base_act + float(residual_weight) * raw_arr[j]).astype(np.float32)
        c_norm = float(np.linalg.norm(comb))
        if c_norm > 1.0 and c_norm > 1e-8:
            comb = comb / c_norm
        out[j] = comb
    return out


class _EnvRunnerState:
    """Maintains per-environment episode accumulators & auto-reset schedule."""

    def __init__(
        self,
        env_idx: int,
        num_envs: int,
        cfg: MasterConfig,
        policy_variant: str,
        base_seed: int,
        stage_num: int,
        modes: Sequence[str],
        curriculum_ratio: float,
        lightweight_telemetry: bool = True,
        build_state: bool = True,
        ep_offset: int = 0,
    ):
        self.env_idx = int(env_idx)
        self.num_envs = int(num_envs)
        self.policy_variant = str(policy_variant).lower()
        self.env = _build_single_env(cfg, self.policy_variant, lightweight_telemetry=lightweight_telemetry, build_state=build_state)
        if self.policy_variant == "residual":
            from models.apf import SAPFNavigator
            self.apf_nav = SAPFNavigator(self.env.active_obstacles, d_safe=cfg.physics.d_safe, v_max=cfg.physics.v_max)
        else:
            self.apf_nav = None
        self.base_seed = int(base_seed)
        self.ep_offset = int(ep_offset)
        self.ep_seq = 0
        self.stage_num = int(stage_num)
        self.modes = list(modes)
        self.curriculum_ratio = float(curriculum_ratio)
        self._init_acc()

    def _init_acc(self) -> None:
        self.ep_reward = 0.0
        self.ep_steps = 0
        self.ep_min_obs_c = 50.0
        self.ep_min_peer_d = 100.0
        self.ep_obs_cols = 0
        self.ep_peer_cols = 0
        self.ep_phys_obs_cols = 0
        self.ep_phys_peer_cols = 0
        self.ep_margin_viols = 0
        self.ep_prev_cols = 0
        self.ep_vel_viols = 0
        self.ep_acc_viols = 0
        self.ep_emerg_brake = 0
        self.corr_norm_sum = 0.0
        self.corr_norm_cnt = 0
        self.rew_comp = {
            k: 0.0
            for k in (
                "progress", "arrival", "fleet_arrival", "obstacle_collision", "peer_collision",
                "intervention", "near_obstacle", "near_peer", "boundary", "energy", "smoothness",
                "time", "path_progress", "deviation",
            )
        }
        self.current_mode = self.modes[0]
        self.current_seed = self.base_seed

    def set_schedule(self, stage_num: int, modes: Sequence[str], curriculum_ratio: float) -> None:
        self.stage_num = int(stage_num)
        self.modes = list(modes)
        self.curriculum_ratio = float(curriculum_ratio)

    def reset_next(self) -> Tuple[np.ndarray, np.ndarray]:
        self.ep_seq += 1
        ep_global_idx = self.ep_offset + (self.ep_seq - 1) * self.num_envs + self.env_idx + 1
        mode = self.modes[(ep_global_idx - 1) % len(self.modes)]
        seed = self.base_seed + ep_global_idx * 13
        obs_d, state = self.env.reset(seed=seed, scenario_mode=mode, curriculum_ratio=self.curriculum_ratio)
        if self.apf_nav is not None:
            self.apf_nav.update_obstacles(self.env.active_obstacles)
        self._init_acc()
        self.current_mode = mode
        self.current_seed = seed
        obs_arr = np.stack([obs_d[j] for j in range(self.env.num_uavs)], axis=0).astype(np.float32)
        return obs_arr, np.asarray(state, dtype=np.float32)

    def step(self, act_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, bool, bool, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[Dict[str, Any]]]:
        act_dict = (
            _compose_residual_apf_arr(self.env, act_arr, self.apf_nav, self.env.cfg.perception.residual_weight)
            if self.policy_variant == "residual"
            else {j: act_arr[j] for j in range(self.env.num_uavs)}
        )
        nobs_d, nstate, rew, done, info = self.env.step(act_dict)
        n = self.env.num_uavs

        self.ep_reward += float(rew)
        self.ep_steps += 1
        self.ep_min_obs_c = min(self.ep_min_obs_c, float(info.get("min_obstacle_clearance", 50.0)))
        self.ep_min_peer_d = min(self.ep_min_peer_d, float(info.get("min_inter_uav_separation", 100.0)))
        self.ep_obs_cols += int(info.get("actual_obstacle_collisions", 0))
        self.ep_peer_cols += int(info.get("actual_peer_collisions", 0))
        self.ep_phys_obs_cols += int(info.get("physical_obstacle_collisions", 0))
        self.ep_phys_peer_cols += int(info.get("physical_peer_collisions", 0))
        self.ep_margin_viols += int(info.get("safety_margin_violations", 0))
        self.ep_prev_cols += int(info.get("prevented_collisions", 0))
        self.ep_vel_viols += int(info.get("velocity_limit_violations", 0))
        self.ep_acc_viols += int(info.get("acceleration_limit_violations", 0))
        self.ep_emerg_brake += int(info.get("emergency_braking_events", 0))
        self.corr_norm_sum += float(np.linalg.norm(act_arr, axis=-1).sum())
        self.corr_norm_cnt += n

        rc = info.get("reward_components", {})
        for k in self.rew_comp:
            self.rew_comp[k] += float(rc.get(k, 0.0))

        indiv_arr = np.array([float(info["individual_rewards"][j]) for j in range(n)], dtype=np.float32)
        was_arr = info.get("was_arrived")
        mask_arr = (
            np.array([0.0 if bool(was_arr.get(j, False)) else 1.0 for j in range(n)], dtype=np.float32)
            if was_arr is not None
            else np.ones((n,), dtype=np.float32)
        )
        terminated = bool(info.get("terminated", False))

        if done:
            term_obs = np.stack([nobs_d[j] for j in range(n)], axis=0).astype(np.float32) if not terminated else None
            term_state = np.asarray(nstate, dtype=np.float32) if not terminated else None
            arr_steps = [s for s in self.env.first_arrival_steps.values() if s is not None]
            summary = {
                "env_idx": self.env_idx,
                "stage": self.stage_num,
                "scenario_mode": self.current_mode,
                "train_seed": self.current_seed,
                "episode_reward": round(self.ep_reward, 4),
                "episode_length": int(self.ep_steps),
                "fleet_success": 1 if info.get("collision_free_fleet_success", False) else 0,
                "fleet_arrived": 1 if info.get("fleet_arrived", False) else 0,
                "physical_collision_free_success": 1 if info.get("physical_collision_free_fleet_success", False) else 0,
                "arrival_rate": round(float(info.get("final_arrival_rate", 0.0)), 2),
                "first_arrival_step_mean": round(float(np.mean(arr_steps)) if arr_steps else float(self.env.episode_length), 2),
                "proposed_collisions": int(self.env.episode_proposed_collisions),
                "prevented_collisions": int(self.ep_prev_cols),
                "physical_collisions": int(self.ep_phys_obs_cols + self.ep_phys_peer_cols),
                "safety_margin_violations": int(self.ep_margin_viols),
                "actual_collisions": int(self.env.episode_actual_collisions),
                "actual_obstacle_collisions": int(self.ep_obs_cols),
                "actual_peer_collisions": int(self.ep_peer_cols),
                "velocity_limit_violations": int(self.ep_vel_viols),
                "acceleration_limit_violations": int(self.ep_acc_viols),
                "emergency_braking_events": int(self.ep_emerg_brake),
                "interventions": int(self.env.episode_interventions),
                "min_obstacle_clearance": round(self.ep_min_obs_c, 3),
                "min_inter_uav_separation": round(self.ep_min_peer_d, 3),
                "fleet_energy_to_goal": round(float(info.get("fleet_energy_to_goal", 0.0)), 2),
                "fleet_path_length_to_goal": round(float(info.get("fleet_path_length_to_goal", 0.0)), 2),
                "mean_smoothness": round(float(np.mean(list(self.env.cumulative_jerk_sum.values()))) / max(1, self.ep_steps), 4),
                "mean_correction_norm": round(self.corr_norm_sum / max(1, self.corr_norm_cnt), 4),
                **{f"rew_{k}": round(v, 4) for k, v in self.rew_comp.items()},
            }
            next_obs, next_state = self.reset_next()
            return next_obs, next_state, float(rew), True, terminated, indiv_arr, mask_arr, term_obs, term_state, summary

        next_obs = np.stack([nobs_d[j] for j in range(n)], axis=0).astype(np.float32)
        return next_obs, np.asarray(nstate, dtype=np.float32), float(rew), False, False, indiv_arr, mask_arr, None, None, None


def _vec_worker_main(conn: Any, env_idx: int, num_envs: int, cfg: MasterConfig, policy_variant: str, base_seed: int, stage_num: int, modes: Sequence[str], curriculum_ratio: float, build_state: bool, ep_offset: int = 0) -> None:
    """Persistent Windows spawn worker main loop."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass

    runner = _EnvRunnerState(
        env_idx=env_idx,
        num_envs=num_envs,
        cfg=cfg,
        policy_variant=policy_variant,
        base_seed=base_seed,
        stage_num=stage_num,
        modes=modes,
        curriculum_ratio=curriculum_ratio,
        lightweight_telemetry=True,
        build_state=build_state,
        ep_offset=ep_offset,
    )
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "reset":
                conn.send(runner.reset_next())
            elif cmd == "step":
                conn.send(runner.step(payload))
            elif cmd == "set_schedule":
                st, md, rt = payload
                runner.set_schedule(st, md, rt)
                conn.send(True)
            elif cmd == "close":
                conn.send(True)
                break
    except EOFError:
        pass
    finally:
        conn.close()


class SyncVectorNavEnv:
    """In-process synchronous vectorized wrapper over E independent MultiUAVEnv/AStarGuidedEnv instances."""

    def __init__(
        self,
        cfg: MasterConfig,
        policy_variant: str,
        num_envs: int = 1,
        base_seed: int = 42,
        stage_num: int = 1,
        modes: Sequence[str] = ("obstacle_free",),
        curriculum_ratio: float = 1.0,
        build_state: bool = True,
        ep_offset: int = 0,
    ):
        self.num_envs = int(num_envs)
        self.build_state = bool(build_state)
        self.runners = [
            _EnvRunnerState(
                env_idx=i,
                num_envs=self.num_envs,
                cfg=cfg,
                policy_variant=policy_variant,
                base_seed=base_seed,
                stage_num=stage_num,
                modes=modes,
                curriculum_ratio=curriculum_ratio,
                lightweight_telemetry=True,
                build_state=build_state,
                ep_offset=ep_offset,
            )
            for i in range(self.num_envs)
        ]
        e0 = self.runners[0].env
        self.num_uavs = e0.num_uavs
        self.obs_dim = e0.obs_dim
        self.state_dim = e0.state_dim
        self.episode_length = e0.episode_length
        self.closed = False

    def reset(self) -> Tuple[np.ndarray, np.ndarray]:
        res = [r.reset_next() for r in self.runners]
        obs_b = np.stack([x[0] for x in res], axis=0).astype(np.float32)
        state_b = np.stack([x[1] for x in res], axis=0).astype(np.float32)
        return obs_b, state_b

    def set_schedule(self, stage_num: int, modes: Sequence[str], curriculum_ratio: float) -> None:
        for r in self.runners:
            r.set_schedule(stage_num, modes, curriculum_ratio)

    def step(self, acts_batch: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, Optional[np.ndarray], Optional[np.ndarray]]], List[Dict[str, Any]]]:
        E = self.num_envs
        N = self.num_uavs
        next_obs = np.empty((E, N, self.obs_dim), dtype=np.float32)
        next_state = np.empty((E, self.state_dim), dtype=np.float32)
        rews = np.empty((E,), dtype=np.float32)
        dones = np.empty((E,), dtype=bool)
        terms = np.empty((E,), dtype=bool)
        indiv_rews = np.empty((E, N), dtype=np.float32)
        active_masks = np.empty((E, N), dtype=np.float32)
        trunc_boots: List[Tuple[int, Optional[np.ndarray], Optional[np.ndarray]]] = []
        completed_summaries: List[Dict[str, Any]] = []

        for i, r in enumerate(self.runners):
            no, ns, rw, dn, tm, ir, am, tobs, tst, summ = r.step(acts_batch[i])
            next_obs[i] = no
            next_state[i] = ns
            rews[i] = rw
            dones[i] = dn
            terms[i] = tm
            indiv_rews[i] = ir
            active_masks[i] = am
            if dn and not tm:
                trunc_boots.append((i, tobs, tst))
            if summ is not None:
                completed_summaries.append(summ)

        return next_obs, next_state, rews, dones, terms, indiv_rews, active_masks, trunc_boots, completed_summaries

    def close(self) -> None:
        self.closed = True


class SubprocVectorNavEnv:
    """Windows-safe persistent `spawn` multiprocessing vectorized environment runner."""

    def __init__(
        self,
        cfg: MasterConfig,
        policy_variant: str,
        num_envs: int = 4,
        base_seed: int = 42,
        stage_num: int = 1,
        modes: Sequence[str] = ("obstacle_free",),
        curriculum_ratio: float = 1.0,
        build_state: bool = True,
        ep_offset: int = 0,
    ):
        self.num_envs = int(num_envs)
        self.build_state = bool(build_state)
        probe_env = _build_single_env(cfg, policy_variant, lightweight_telemetry=True, build_state=False)
        self.num_uavs = probe_env.num_uavs
        self.obs_dim = probe_env.obs_dim
        self.state_dim = probe_env.state_dim
        self.episode_length = probe_env.episode_length
        del probe_env

        ctx = mp.get_context("spawn")
        self.parent_conns: List[Any] = []
        self.procs: List[Any] = []
        self.closed = False

        for i in range(self.num_envs):
            parent_c, child_c = ctx.Pipe()
            proc = ctx.Process(
                target=_vec_worker_main,
                args=(child_c, i, self.num_envs, cfg, policy_variant, base_seed, stage_num, list(modes), curriculum_ratio, build_state, ep_offset),
                daemon=True,
            )
            proc.start()
            child_c.close()
            self.parent_conns.append(parent_c)
            self.procs.append(proc)

    def reset(self) -> Tuple[np.ndarray, np.ndarray]:
        for c in self.parent_conns:
            c.send(("reset", None))
        res = [c.recv() for c in self.parent_conns]
        obs_b = np.stack([x[0] for x in res], axis=0).astype(np.float32)
        state_b = np.stack([x[1] for x in res], axis=0).astype(np.float32)
        return obs_b, state_b

    def set_schedule(self, stage_num: int, modes: Sequence[str], curriculum_ratio: float) -> None:
        msg = ("set_schedule", (int(stage_num), list(modes), float(curriculum_ratio)))
        for c in self.parent_conns:
            c.send(msg)
        for c in self.parent_conns:
            c.recv()

    def step(self, acts_batch: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, Optional[np.ndarray], Optional[np.ndarray]]], List[Dict[str, Any]]]:
        for i, c in enumerate(self.parent_conns):
            c.send(("step", acts_batch[i]))

        E = self.num_envs
        N = self.num_uavs
        next_obs = np.empty((E, N, self.obs_dim), dtype=np.float32)
        next_state = np.empty((E, self.state_dim), dtype=np.float32)
        rews = np.empty((E,), dtype=np.float32)
        dones = np.empty((E,), dtype=bool)
        terms = np.empty((E,), dtype=bool)
        indiv_rews = np.empty((E, N), dtype=np.float32)
        active_masks = np.empty((E, N), dtype=np.float32)
        trunc_boots: List[Tuple[int, Optional[np.ndarray], Optional[np.ndarray]]] = []
        completed_summaries: List[Dict[str, Any]] = []

        for i, c in enumerate(self.parent_conns):
            no, ns, rw, dn, tm, ir, am, tobs, tst, summ = c.recv()
            next_obs[i] = no
            next_state[i] = ns
            rews[i] = rw
            dones[i] = dn
            terms[i] = tm
            indiv_rews[i] = ir
            active_masks[i] = am
            if dn and not tm:
                trunc_boots.append((i, tobs, tst))
            if summ is not None:
                completed_summaries.append(summ)

        return next_obs, next_state, rews, dones, terms, indiv_rews, active_masks, trunc_boots, completed_summaries

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        for c in self.parent_conns:
            try:
                c.send(("close", None))
                c.recv()
                c.close()
            except Exception:
                pass
        for p in self.procs:
            try:
                p.join(timeout=2.0)
                if p.is_alive():
                    p.terminate()
            except Exception:
                pass


def make_vec_env(
    cfg: MasterConfig,
    policy_variant: str,
    num_envs: int = 1,
    backend: str = "auto",
    base_seed: int = 42,
    stage_num: int = 1,
    modes: Sequence[str] = ("obstacle_free",),
    curriculum_ratio: float = 1.0,
    build_state: bool = True,
    ep_offset: int = 0,
):
    """Creates either SyncVectorNavEnv or SubprocVectorNavEnv cleanly."""
    mode = str(backend).lower().strip()
    n = max(1, int(num_envs))
    if mode == "auto":
        if n == 1 or (str(policy_variant).lower() == "pure" and n <= 4):
            mode = "sync"
        else:
            mode = "subproc"
    if mode == "sync":
        return SyncVectorNavEnv(
            cfg=cfg, policy_variant=policy_variant, num_envs=n,
            base_seed=base_seed, stage_num=stage_num, modes=modes,
            curriculum_ratio=curriculum_ratio, build_state=build_state,
            ep_offset=ep_offset,
        )
    if mode == "subproc":
        return SubprocVectorNavEnv(
            cfg=cfg, policy_variant=policy_variant, num_envs=n,
            base_seed=base_seed, stage_num=stage_num, modes=modes,
            curriculum_ratio=curriculum_ratio, build_state=build_state,
            ep_offset=ep_offset,
        )
    raise ValueError(f"Unknown vec_backend={backend!r}. Expected 'auto', 'sync', or 'subproc'.")
