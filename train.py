"""Navigation-Only Multi-UAV MARL Training Pipeline.

Supports:
- Algorithms: `mappo` (CTDE), `ippo` (DTDE), `maddpg` (Off-policy), `cppo` (CTCE)
- Policy variants: `pure`, `residual`, `astar_residual`, `hpa_residual`
- Simultaneous 4-UAV training (+ `--num_uavs 1 --allow_single_uav_diagnostic` Stage-1 debugging)
- Actual Parallel Environments: `--num_envs 1/2/4/8/16` (`sync` or Windows-safe persistent `subproc`)
  as well as `--rollout_episodes` sequential rollouts
- Identical Interaction Budgets (`--total_env_steps`) & Early Stopping (`--early_stop`, `--patience`)
- Controlled Matched-Reward comparison (`--reward_sharing matched_team` vs `individual`)
- Adaptive vs Step/Episode-Matched Curriculum (`--curriculum_schedule adaptive|matched_fixed`)
- Complete Experiment Provenance (`*_manifest.json` with git commit, branch, config, ckpt SHA-256)
"""

import argparse
from dataclasses import asdict
import csv
import hashlib
import json
import os
import subprocess
import time
import tracemalloc
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch

from config import ENV_PRESETS, MasterConfig, get_preset_config
from env import AStarGuidedEnv, MultiUAVEnv, make_vec_env
from models import (
    CPPOAgent,
    IPPOAgent,
    MADDPGAgent,
    MAPPOAgent,
    SAPFNavigator,
)
from utils.device import DeviceManager, set_global_seeds


CURRICULUM_STAGES = [
    {"stage": 1, "name": "obstacle_free", "modes": ["obstacle_free"], "ratio": 0.45, "min_eps": 25, "gate_sr": 0.75},
    {"stage": 2, "name": "sparse_coop_obstacles", "modes": ["sparse", "obstacle_constrained"], "ratio": 0.60, "min_eps": 35, "gate_sr": 0.65},
    {"stage": 3, "name": "cooperative_maneuvers", "modes": ["crossing", "opposing", "merging", "swap", "corridor"], "ratio": 0.75, "min_eps": 45, "gate_sr": 0.60},
    {
        "stage": 4,
        "name": "cooperative_crossing_bottleneck",
        "modes": ["crossing", "opposing", "bottleneck", "merging", "swap", "single_obstacle", "obstacle_constrained"],
        "ratio": 0.85,
        "min_eps": 55,
        "gate_sr": 0.60,
    },
    {"stage": 5, "name": "cluttered_coordination", "modes": ["eight_obstacles", "dense", "chokepoint", "canyon", "spheres"], "ratio": 0.95, "min_eps": 70, "gate_sr": 0.55},
    {
        "stage": 6,
        "name": "mature_cooperative_mix",
        # ~9% independent control, ~27% crossing/swap, ~18% opposing, ~18% bottleneck, ~27% obstacle-constrained/merging/dense
        "modes": ["default", "crossing", "crossing", "swap", "opposing", "opposing", "bottleneck", "bottleneck", "merging", "dense", "obstacle_constrained"],
        "ratio": 1.00,
        "min_eps": 999999,
        "gate_sr": 1.01,
    },
]

CSV_COLUMNS = [
    "episode",
    "total_env_steps",
    "stage",
    "stage_steps",
    "scenario_mode",
    "train_seed",
    "episode_reward",
    "episode_length",
    "fleet_success",
    "fleet_arrived",
    "physical_collision_free_success",
    "arrival_rate",
    "first_arrival_step_mean",
    "proposed_collisions",
    "prevented_collisions",
    "physical_collisions",
    "safety_margin_violations",
    "actual_collisions",
    "actual_obstacle_collisions",
    "actual_peer_collisions",
    "velocity_limit_violations",
    "acceleration_limit_violations",
    "emergency_braking_events",
    "interventions",
    "min_obstacle_clearance",
    "min_inter_uav_separation",
    "fleet_energy_to_goal",
    "fleet_path_length_to_goal",
    "mean_smoothness",
    "mean_correction_norm",
    "actor_loss",
    "critic_loss",
    "explained_variance",
    "entropy",
    "approx_kl",
    "clip_fraction",
    "actor_grad_norm",
    "critic_grad_norm",
    "last_val_episode",
    "val_fleet_success",
    "val_fleet_arrived",
    "val_arrival_rate",
    "val_collision_rate",
    "val_constraint_violation_rate",
    "val_mean_reward",
    "rew_progress",
    "rew_arrival",
    "rew_fleet_arrival",
    "rew_obstacle_collision",
    "rew_peer_collision",
    "rew_intervention",
    "rew_near_obstacle",
    "rew_near_peer",
    "rew_boundary",
    "rew_energy",
    "rew_smoothness",
    "rew_time",
    "rew_path_progress",
    "rew_deviation",
    "wall_clock_sec",
    "episode_duration_s",
    "env_time_s",
    "inference_time_s",
    "update_time_s",
    "val_time_s",
    "io_time_s",
    "env_steps_per_sec",
]


def _sync_cuda_dev(device: Any) -> None:
    if getattr(device, "type", str(device)) == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def _file_sha256(path: Optional[str]) -> Optional[str]:
    if not path or not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_provenance() -> Dict[str, Any]:
    info: Dict[str, Any] = {"git_commit": None, "git_branch": None, "git_dirty": None}
    try:
        info["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
        info["git_branch"] = subprocess.check_output(["git", "branch", "--show-current"], stderr=subprocess.DEVNULL).decode().strip()
        st = subprocess.check_output(["git", "status", "--porcelain"], stderr=subprocess.DEVNULL).decode().strip()
        info["git_dirty"] = bool(len(st) > 0)
    except Exception:
        pass
    return info


def build_config_from_args(args: argparse.Namespace) -> MasterConfig:
    cfg = get_preset_config(args.preset)
    cfg.physics.num_uavs = int(args.num_uavs)
    cfg.perception.allow_single_uav_diagnostic = bool(args.allow_single_uav_diagnostic)
    cfg.perception.sensing_radius = float(args.sensing_radius)
    cfg.perception.residual_weight = float(args.residual_weight)
    cfg.perception.residual_max_ratio = float(args.residual_max_ratio)

    cfg.planner.planner_type = str(args.planner).lower()
    cfg.planner.region_size = float(args.region_size)
    cfg.planner.voxel_resolution = float(args.voxel_res)

    cfg.rewards.reward_profile = str(args.reward_profile)
    cfg.rewards.reward_mode = str(args.reward_mode)
    cfg.rewards.reward_sharing = str(args.reward_sharing)

    cfg.mappo.hidden_dim = int(args.hidden_dim)
    cfg.mappo.critic_hidden_dim = int(args.critic_hidden_dim)
    cfg.mappo.actor_lr = float(args.actor_lr)
    cfg.mappo.critic_lr = float(args.critic_lr)
    cfg.mappo.gamma = float(args.gamma)
    cfg.mappo.gae_lambda = float(args.gae_lambda)
    cfg.mappo.clip_epsilon = float(args.clip_epsilon)
    policy_str = str(getattr(args, "policy", "hpa_residual")).lower()
    if getattr(args, "entropy_coef", None) is not None:
        cfg.mappo.entropy_coef = float(args.entropy_coef)
    else:
        cfg.mappo.entropy_coef = 0.002 if policy_str in ("hpa_residual", "astar_residual") else 0.01
    cfg.mappo.ppo_epochs = int(args.ppo_epochs)
    cfg.mappo.batch_size = int(args.batch_size)
    cfg.mappo.rollout_episodes = int(args.rollout_episodes)
    cfg.mappo.normalize_values = bool(args.normalize_values)
    cfg.mappo.num_episodes = int(args.episodes)
    cfg.mappo.episode_length = int(args.episode_length)
    return cfg


def create_env(
    cfg: MasterConfig,
    policy_variant: str,
    lightweight_telemetry: bool = True,
    build_state: bool = True,
) -> MultiUAVEnv:
    if policy_variant in ("hpa_residual", "astar_residual"):
        planner_type = "hpa" if policy_variant == "hpa_residual" else "astar"
        return AStarGuidedEnv(
            cfg=cfg,
            planner_type=planner_type,
            lightweight_telemetry=lightweight_telemetry,
            build_state=build_state,
        )
    return MultiUAVEnv(
        cfg=cfg,
        has_path_context=False,
        lightweight_telemetry=lightweight_telemetry,
        build_state=build_state,
    )


def create_agent(args: argparse.Namespace, cfg: MasterConfig, obs_dim: int, state_dim: int, num_uavs: int) -> Any:
    algo = str(args.algo).lower()
    policy = str(args.policy).lower()
    action_scale = float(cfg.perception.residual_max_ratio) if policy in ("hpa_residual", "astar_residual") else 1.0

    if algo == "mappo":
        return MAPPOAgent(
            obs_dim=obs_dim,
            state_dim=state_dim,
            num_uavs=num_uavs,
            hidden_dim=cfg.mappo.hidden_dim,
            critic_hidden_dim=cfg.mappo.critic_hidden_dim,
            v_max=cfg.physics.v_max,
            delta_t=cfg.physics.delta_t,
            d_safe=cfg.physics.d_safe,
            reach_tolerance=cfg.physics.reach_tolerance,
            actor_lr=cfg.mappo.actor_lr,
            critic_lr=cfg.mappo.critic_lr,
            gamma=cfg.mappo.gamma,
            gae_lambda=cfg.mappo.gae_lambda,
            clip_epsilon=cfg.mappo.clip_epsilon,
            entropy_coef=cfg.mappo.entropy_coef,
            ppo_epochs=cfg.mappo.ppo_epochs,
            batch_size=cfg.mappo.batch_size,
            policy_variant=policy,
            action_scale=action_scale,
            has_path_context=(policy in ("hpa_residual", "astar_residual")),
            sensing_radius=cfg.perception.sensing_radius,
            planner_type=cfg.planner.planner_type if policy in ("hpa_residual", "astar_residual") else "none",
            region_size=cfg.planner.region_size,
            voxel_resolution=cfg.planner.voxel_resolution,
            reward_mode=cfg.rewards.reward_mode,
            normalize_values=cfg.mappo.normalize_values,
            bounded_gaussian=(
                bool(args.bounded_gaussian)
                if getattr(args, "bounded_gaussian", None) is not None
                else (policy in ("hpa_residual", "astar_residual"))
            ),
            device=args.device,
        )
    if algo == "ippo":
        return IPPOAgent(
            obs_dim=obs_dim,
            num_uavs=num_uavs,
            hidden_dim=cfg.mappo.hidden_dim,
            critic_hidden_dim=cfg.mappo.critic_hidden_dim,
            v_max=cfg.physics.v_max,
            delta_t=cfg.physics.delta_t,
            d_safe=cfg.physics.d_safe,
            reach_tolerance=cfg.physics.reach_tolerance,
            sensing_radius=cfg.perception.sensing_radius,
            actor_lr=cfg.mappo.actor_lr,
            critic_lr=cfg.mappo.critic_lr,
            gamma=cfg.mappo.gamma,
            gae_lambda=cfg.mappo.gae_lambda,
            clip_epsilon=cfg.mappo.clip_epsilon,
            entropy_coef=cfg.mappo.entropy_coef,
            ppo_epochs=cfg.mappo.ppo_epochs,
            batch_size=cfg.mappo.batch_size,
            normalize_values=cfg.mappo.normalize_values,
            device=args.device,
        )
    if algo == "cppo":
        return CPPOAgent(
            state_dim=state_dim,
            num_uavs=num_uavs,
            hidden_dim=cfg.mappo.hidden_dim,
            critic_hidden_dim=cfg.mappo.critic_hidden_dim,
            v_max=cfg.physics.v_max,
            delta_t=cfg.physics.delta_t,
            d_safe=cfg.physics.d_safe,
            reach_tolerance=cfg.physics.reach_tolerance,
            sensing_radius=cfg.perception.sensing_radius,
            actor_lr=cfg.mappo.actor_lr,
            critic_lr=cfg.mappo.critic_lr,
            gamma=cfg.mappo.gamma,
            gae_lambda=cfg.mappo.gae_lambda,
            clip_epsilon=cfg.mappo.clip_epsilon,
            entropy_coef=cfg.mappo.entropy_coef,
            ppo_epochs=cfg.mappo.ppo_epochs,
            batch_size=cfg.mappo.batch_size,
            normalize_values=cfg.mappo.normalize_values,
            device=args.device,
        )
    if algo == "maddpg":
        return MADDPGAgent(
            obs_dim=obs_dim,
            state_dim=state_dim,
            num_uavs=num_uavs,
            hidden_dim=cfg.mappo.hidden_dim,
            critic_hidden_dim=cfg.mappo.critic_hidden_dim,
            v_max=cfg.physics.v_max,
            delta_t=cfg.physics.delta_t,
            d_safe=cfg.physics.d_safe,
            reach_tolerance=cfg.physics.reach_tolerance,
            sensing_radius=cfg.perception.sensing_radius,
            batch_size=cfg.mappo.batch_size,
            device=args.device,
        )
    raise ValueError(f"Unsupported algo={algo!r}")


def _compose_residual_apf_actions(
    env: MultiUAVEnv,
    raw_actions: Dict[int, np.ndarray],
    apf_nav: Optional[SAPFNavigator],
    residual_weight: float,
) -> Dict[int, np.ndarray]:
    if apf_nav is None:
        return raw_actions
    p_cfg = env.cfg.physics
    v_max = max(1e-6, float(p_cfg.v_max))
    peer_positions = {k: env.positions[k] for k in range(env.num_uavs)}
    out: Dict[int, np.ndarray] = {}
    for j in range(env.num_uavs):
        f_net, _ = apf_nav.compute_force(j, env.positions[j], env.stations[j], peer_positions)
        f_norm = float(np.linalg.norm(f_net))
        base_act = ((f_net / f_norm) * min(1.0, f_norm / v_max)) if f_norm > 1e-4 else np.zeros(3, dtype=np.float32)
        comb = (base_act + float(residual_weight) * raw_actions[j]).astype(np.float32)
        c_norm = float(np.linalg.norm(comb))
        if c_norm > 1.0 and c_norm > 1e-8:
            comb = (comb / c_norm).astype(np.float32)
        out[j] = comb
    return out


def evaluate_held_out(
    agent: Any,
    algo: str,
    policy: str,
    val_env: MultiUAVEnv,
    base_seed: int,
    num_episodes: int,
    modes: List[str],
    curriculum_ratio: float = 1.0,
) -> Dict[str, float]:
    """Evaluates deterministic policy on disjoint validation seeds without updating weights."""
    clean_succs: List[float] = []
    arrived_succs: List[float] = []
    arr_rates: List[float] = []
    col_rates: List[float] = []
    con_rates: List[float] = []
    ep_rewards: List[float] = []

    apf_nav = (
        SAPFNavigator(val_env.active_obstacles, d_safe=val_env.cfg.physics.d_safe, v_max=val_env.cfg.physics.v_max)
        if policy == "residual"
        else None
    )

    for k in range(num_episodes):
        mode = modes[k % len(modes)]
        seed = 50000 + int(base_seed) + k * 7
        obs, state = val_env.reset(seed=seed, scenario_mode=mode, curriculum_ratio=curriculum_ratio)
        if apf_nav is not None:
            apf_nav.update_obstacles(val_env.active_obstacles)

        total_r = 0.0
        last_info: Dict[str, Any] = {}
        for _ in range(val_env.episode_length):
            if algo == "cppo":
                act_dict, _, _ = agent.select_actions(state, deterministic=True)
            elif algo == "maddpg":
                act_dict = agent.select_actions(obs, deterministic=True)
            else:
                act_dict, _ = agent.select_actions(obs, deterministic=True)

            env_actions = (
                _compose_residual_apf_actions(val_env, act_dict, apf_nav, val_env.cfg.perception.residual_weight)
                if policy == "residual"
                else act_dict
            )
            obs, state, r, done, last_info = val_env.step(env_actions)
            total_r += r
            if done:
                break

        clean_succs.append(1.0 if last_info.get("collision_free_fleet_success", False) else 0.0)
        arrived_succs.append(1.0 if last_info.get("fleet_arrived", False) else 0.0)
        arr_rates.append(float(last_info.get("final_arrival_rate", 0.0)))
        col_rates.append(1.0 if val_env.episode_actual_collisions > 0 else 0.0)
        con_rates.append(1.0 if (val_env.episode_velocity_violations + val_env.episode_acceleration_violations) > 0 else 0.0)
        ep_rewards.append(float(total_r))

    return {
        "clean_success": float(np.mean(clean_succs)),
        "fleet_arrived": float(np.mean(arrived_succs)),
        "arrival_rate": float(np.mean(arr_rates)),
        "collision_rate": float(np.mean(col_rates)),
        "constraint_rate": float(np.mean(con_rates)),
        "mean_reward": float(np.mean(ep_rewards)),
    }


def _target_val_modes(args: argparse.Namespace) -> List[str]:
    if args.preset == "empty":
        return ["obstacle_free"]
    if getattr(args, "stage_override", None) and not args.curriculum:
        idx = max(0, min(len(CURRICULUM_STAGES) - 1, int(args.stage_override) - 1))
        return list(CURRICULUM_STAGES[idx]["modes"])
    if args.curriculum:
        # Never validate/select checkpoints on held-out test topologies ("unseen" / "heldout")!
        return ["crossing", "opposing", "bottleneck", "swap", "merging", "obstacle_constrained", "dense", "default"]
    return [str(args.scenario_mode)]


def train(args: argparse.Namespace) -> Dict[str, Any]:
    if args.torch_threads is not None and int(args.torch_threads) > 0:
        torch.set_num_threads(int(args.torch_threads))
    else:
        # Cap OpenMP threads cleanly for small-MLP MARL to avoid CPU barrier contention
        torch.set_num_threads(min(4, max(1, int(torch.get_num_threads()))))
    set_global_seeds(args.seed)
    cfg = build_config_from_args(args)
    policy = str(args.policy).lower()
    algo = str(args.algo).lower()
    if policy == "hpa_residual":
        cfg.planner.planner_type = "hpa"
    elif policy == "astar_residual":
        cfg.planner.planner_type = "astar"

    num_envs = max(1, int(args.num_envs))
    need_critic_state = (algo != "ippo")
    val_env = create_env(cfg, policy, lightweight_telemetry=True, build_state=False)
    agent = create_agent(args, cfg, obs_dim=val_env.obs_dim, state_dim=val_env.state_dim, num_uavs=val_env.num_uavs)

    curr_stage_idx = (args.stage_override - 1) if args.stage_override else (0 if args.curriculum else 5)
    stage_steps_acc: Dict[int, int] = {s["stage"]: 0 for s in CURRICULUM_STAGES}
    stage_eps_acc: Dict[int, int] = {s["stage"]: 0 for s in CURRICULUM_STAGES}
    stage_episodes = 0
    best_score: Tuple[float, float, float, float] = (-1.0, -1e9, -1.0, -1e9)
    best_clean_sr_streak = 0
    total_env_steps = 0
    start_ep = 0
    completed_episodes = 0
    last_val_ep = 0
    last_val_metrics = {
        "clean_success": 0.0,
        "fleet_arrived": 0.0,
        "arrival_rate": 0.0,
        "collision_rate": 0.0,
        "constraint_rate": 0.0,
        "mean_reward": 0.0,
    }

    if args.resume_from:
        ckpt = agent.load_checkpoint(args.resume_from, actor_only=False, load_optimizers=True)
        extra = ckpt.get("extra_metadata", {}) or {}
        ts = extra.get("train_state") if isinstance(extra.get("train_state"), dict) else extra
        start_ep = int(ts.get("episode", 0))
        completed_episodes = start_ep
        total_env_steps = int(ts.get("total_env_steps", 0))
        if not args.stage_override and "curr_stage_idx" in ts:
            curr_stage_idx = max(0, min(len(CURRICULUM_STAGES) - 1, int(ts["curr_stage_idx"])))
        stage_episodes = int(ts.get("stage_episodes", 0))
        if isinstance(ts.get("stage_steps_acc"), dict):
            for k, v in ts["stage_steps_acc"].items():
                if int(k) in stage_steps_acc:
                    stage_steps_acc[int(k)] = int(v)
        if isinstance(ts.get("stage_eps_acc"), dict):
            for k, v in ts["stage_eps_acc"].items():
                if int(k) in stage_eps_acc:
                    stage_eps_acc[int(k)] = int(v)
        if isinstance(ts.get("best_score"), (list, tuple)):
            bs = [float(x) for x in ts["best_score"]]
            if len(bs) == 4:
                best_score = (bs[0], bs[1], bs[2], bs[3])
            elif len(bs) == 3:
                best_score = (bs[0], bs[1], -1.0, bs[2])
        best_clean_sr_streak = int(ts.get("best_clean_sr_streak", 0))
        last_val_ep = int(ts.get("last_val_ep", start_ep))
        if isinstance(ts.get("last_val_metrics"), dict):
            last_val_metrics.update(ts["last_val_metrics"])
        # Advance global RNG past previously consumed episodes cleanly
        set_global_seeds(int(args.seed) + start_ep * 101)
        print(
            f"[Train] Resumed checkpoint: {args.resume_from} "
            f"(ep={start_ep}, steps={total_env_steps}, stage={curr_stage_idx + 1})"
        )

    uav_suffix = f"_n{val_env.num_uavs}" if int(val_env.num_uavs) != 4 else ""
    run_tag = args.run_name or f"{algo}_{policy}_{args.preset}{uav_suffix}_s{args.seed}"
    ckpt_dir = os.path.join(args.output_dir, "checkpoints", run_tag)
    log_dir = os.path.join(args.output_dir, "logs")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    csv_path = os.path.join(log_dir, f"{run_tag}_training.csv")
    meta_path = os.path.join(log_dir, f"{run_tag}_config.json")
    manifest_path = os.path.join(log_dir, f"{run_tag}_manifest.json")

    DeviceManager.print_diagnostics(
        agent.device,
        seed=args.seed,
        extra_config={
            "Algo / Policy": f"{algo.upper()} / {policy}",
            "Preset / UAVs": f"{args.preset} / {val_env.num_uavs}",
            "Obs / State Dim": f"{val_env.obs_dim} / {val_env.state_dim}",
            "Num Envs / Vec": f"{num_envs} / {args.vec_backend}",
            "Reward Profile": f"{cfg.rewards.reward_profile} ({cfg.rewards.reward_sharing})",
            "Curriculum": f"{args.curriculum} ({args.curriculum_schedule}, stage={curr_stage_idx + 1})",
            "Budget": f"eps={args.episodes} (start_ep={start_ep}), max_steps={args.total_env_steps}",
            "Validation": f"every {args.val_interval} eps x {args.val_episodes} trials",
        },
    )

    with open(meta_path, "w", encoding="utf-8") as mf:
        json.dump(vars(args), mf, indent=2)

    last_diag: Dict[str, float] = {k: 0.0 for k in (
        "actor_loss", "critic_loss", "explained_variance", "entropy",
        "approx_kl", "clip_fraction", "actor_grad_norm", "critic_grad_norm",
    )}

    def _build_train_state(ep_marker: int) -> Dict[str, Any]:
        return {
            "episode": int(ep_marker),
            "total_env_steps": int(total_env_steps),
            "curr_stage_idx": int(curr_stage_idx),
            "stage_episodes": int(stage_episodes),
            "stage_steps_acc": {int(k): int(v) for k, v in stage_steps_acc.items()},
            "stage_eps_acc": {int(k): int(v) for k, v in stage_eps_acc.items()},
            "best_score": [float(x) for x in best_score],
            "best_clean_sr_streak": int(best_clean_sr_streak),
            "last_val_ep": int(last_val_ep),
            "last_val_metrics": dict(last_val_metrics),
        }

    tracemalloc.start()
    t_start = time.perf_counter()

    def _run_validation(ep_marker: int, st_info: Dict[str, Any], st_eps: int) -> Tuple[int, bool]:
        nonlocal best_score, best_clean_sr_streak, last_val_ep, last_val_metrics, stage_episodes
        target_modes = _target_val_modes(args)
        stage_idx_next = curr_stage_idx

        stage_val: Optional[Dict[str, float]] = None
        if (
            args.curriculum
            and args.curriculum_schedule == "adaptive"
            and not args.stage_override
            and curr_stage_idx < len(CURRICULUM_STAGES) - 1
            and st_eps >= st_info["min_eps"]
        ):
            stage_val = evaluate_held_out(
                agent, algo, policy, val_env, args.seed + 1000, max(2, args.val_episodes // 2),
                st_info["modes"], curriculum_ratio=st_info["ratio"],
            )
            if stage_val["clean_success"] >= st_info["gate_sr"]:
                stage_idx_next = curr_stage_idx + 1
                stage_episodes = 0
                nxt = CURRICULUM_STAGES[stage_idx_next]
                print(f"[Curriculum] Ep {ep_marker}: stage {st_info['stage']} cleanSR={stage_val['clean_success']:.2f} -> Stage {nxt['stage']} ({nxt['name']})")

        if stage_val is not None and st_info["modes"] == target_modes and args.val_episodes <= len(st_info["modes"]) * 2:
            val_res = stage_val
        else:
            val_res = evaluate_held_out(
                agent, algo, policy, val_env, args.seed, args.val_episodes, target_modes, curriculum_ratio=1.0
            )
        last_val_metrics = val_res
        last_val_ep = ep_marker
        score = (val_res["clean_success"], -val_res["collision_rate"], val_res["arrival_rate"], val_res["mean_reward"])
        if score > best_score:
            best_score = score
            agent.save_checkpoint(
                os.path.join(ckpt_dir, "best_model.pt"),
                extra_metadata={
                    "episode": ep_marker,
                    "total_env_steps": total_env_steps,
                    "val_fleet_success": val_res["clean_success"],
                    "val_fleet_arrived": val_res["fleet_arrived"],
                    "val_arrival_rate": val_res["arrival_rate"],
                    "val_collision_rate": val_res["collision_rate"],
                    "val_mean_reward": val_res["mean_reward"],
                    "train_state": _build_train_state(ep_marker),
                },
            )

        stop_early = False
        if args.early_stop:
            if val_res["clean_success"] >= float(args.target_success_rate) and val_res["collision_rate"] <= 0.0:
                best_clean_sr_streak += 1
            else:
                best_clean_sr_streak = 0
            if best_clean_sr_streak >= int(args.patience):
                print(f"[EarlyStop] Triggered at Ep {ep_marker} ({best_clean_sr_streak} consecutive clean validations >= {args.target_success_rate:.2f}).")
                stop_early = True
        return stage_idx_next, stop_early

    max_eps = int(args.episodes)
    max_steps_budget = (
        int(args.total_env_steps)
        if (args.total_env_steps is not None and int(args.total_env_steps) > 0)
        else None
    )
    early_stopped = False

    append_csv = bool(args.resume_from and start_ep > 0 and os.path.exists(csv_path) and os.path.getsize(csv_path) > 0)
    with open(csv_path, "a" if append_csv else "w", newline="", encoding="utf-8") as csv_f:
        writer = csv.DictWriter(csv_f, fieldnames=CSV_COLUMNS)
        if not append_csv:
            writer.writeheader()

        if num_envs == 1 and args.vec_backend != "subproc":
            # Fast single-env sequential loop (supports all 4 algos & exact sequential rollout_episodes)
            env = create_env(cfg, policy, lightweight_telemetry=True, build_state=need_critic_state)
            apf_nav = SAPFNavigator(env.active_obstacles, d_safe=cfg.physics.d_safe, v_max=cfg.physics.v_max) if policy == "residual" else None

            for ep in range(start_ep + 1, max_eps + 1):
                if max_steps_budget is not None and total_env_steps >= max_steps_budget:
                    break
                if args.curriculum and args.curriculum_schedule == "matched_fixed" and not args.stage_override:
                    frac = float(total_env_steps / max_steps_budget) if max_steps_budget else float((ep - 1) / max(1, max_eps))
                    curr_stage_idx = min(len(CURRICULUM_STAGES) - 1, int(frac * len(CURRICULUM_STAGES)))

                stage_info = CURRICULUM_STAGES[curr_stage_idx]
                if args.curriculum or args.stage_override:
                    mode = stage_info["modes"][(ep - 1) % len(stage_info["modes"])]
                    curr_ratio = float(stage_info["ratio"])
                    stage_num = int(stage_info["stage"])
                else:
                    mode = str(args.scenario_mode)
                    curr_ratio = 1.0
                    stage_num = 6

                ep_t0 = time.perf_counter()
                ep_env_s = ep_inf_s = ep_upd_s = ep_val_s = ep_io_s = 0.0
                train_seed = int(args.seed) + ep * 13
                t_e0 = time.perf_counter()
                obs, state = env.reset(seed=train_seed, scenario_mode=mode, curriculum_ratio=curr_ratio)
                if apf_nav is not None:
                    apf_nav.update_obstacles(env.active_obstacles)
                ep_env_s += time.perf_counter() - t_e0

                ep_reward = 0.0
                ep_steps = 0
                ep_min_obs_c = 50.0
                ep_min_peer_d = 100.0
                ep_actual_obs_col = 0
                ep_actual_peer_col = 0
                ep_phys_cols = 0
                ep_margin_viols = 0
                ep_prev_cols = 0
                ep_vel_viols = 0
                ep_acc_viols = 0
                ep_emerg_brake = 0
                corr_norms: List[float] = []
                rew_comp_acc = {k: 0.0 for k in (
                    "progress", "arrival", "fleet_arrival", "obstacle_collision", "peer_collision",
                    "intervention", "near_obstacle", "near_peer", "boundary", "energy", "smoothness",
                    "time", "path_progress", "deviation",
                )}
                last_info: Dict[str, Any] = {}

                for _ in range(env.episode_length):
                    _sync_cuda_dev(agent.device)
                    t_i0 = time.perf_counter()
                    if algo == "cppo":
                        act_dict, act_arr, lp_val = agent.select_actions(state, deterministic=False)
                        val_est = agent.get_value(state)
                    elif algo == "maddpg":
                        act_dict = agent.select_actions(obs, deterministic=False)
                    elif algo == "ippo":
                        act_dict, lp_dict = agent.select_actions(obs, deterministic=False)
                        val_dict = agent.get_values(obs)
                    else:
                        act_dict, lp_dict = agent.select_actions(obs, deterministic=False)
                        val_est = agent.get_value(state)
                    _sync_cuda_dev(agent.device)
                    ep_inf_s += time.perf_counter() - t_i0

                    t_e0 = time.perf_counter()
                    env_actions = _compose_residual_apf_actions(env, act_dict, apf_nav, cfg.perception.residual_weight) if policy == "residual" else act_dict
                    next_obs, next_state, reward, done, info = env.step(env_actions)
                    ep_env_s += time.perf_counter() - t_e0
                    ep_reward += reward
                    ep_steps += 1
                    total_env_steps += 1
                    stage_steps_acc[stage_num] += 1

                    ep_min_obs_c = min(ep_min_obs_c, float(info.get("min_obstacle_clearance", 50.0)))
                    ep_min_peer_d = min(ep_min_peer_d, float(info.get("min_inter_uav_separation", 100.0)))
                    ep_actual_obs_col += int(info.get("actual_obstacle_collisions", 0))
                    ep_actual_peer_col += int(info.get("actual_peer_collisions", 0))
                    ep_phys_cols += int(info.get("physical_collisions", 0))
                    ep_margin_viols += int(info.get("safety_margin_violations", 0))
                    ep_prev_cols += int(info.get("prevented_collisions", 0))
                    ep_vel_viols += int(info.get("velocity_limit_violations", 0))
                    ep_acc_viols += int(info.get("acceleration_limit_violations", 0))
                    ep_emerg_brake += int(info.get("emergency_braking_events", 0))
                    for j in range(env.num_uavs):
                        corr_norms.append(float(np.linalg.norm(act_dict[j])))
                    rc = info.get("reward_components", {})
                    for k in rew_comp_acc:
                        rew_comp_acc[k] += float(rc.get(k, 0.0))

                    if algo == "mappo":
                        agent.buffer.add(obs, state, act_dict, lp_dict, reward, done, val_est, terminated=info["terminated"], was_arrived_dict=info.get("was_arrived"))
                    elif algo == "ippo":
                        agent.buffer.add(obs, act_dict, lp_dict, info["individual_rewards"], done, val_dict, terminated=info["terminated"], active_mask_dict=info.get("was_arrived"))
                    elif algo == "cppo":
                        agent.buffer.add(state, act_arr, lp_val, reward, done, val_est, terminated=info["terminated"], was_arrived_dict=info.get("was_arrived"))
                    elif algo == "maddpg":
                        agent.buffer.add(
                            obs, state, act_dict, reward, next_obs, next_state, done,
                            terminated=info["terminated"], was_arrived_dict=info.get("was_arrived"),
                        )
                        if total_env_steps % 4 == 0:
                            _sync_cuda_dev(agent.device)
                            t_u0 = time.perf_counter()
                            last_diag = agent.update()
                            _sync_cuda_dev(agent.device)
                            ep_upd_s += time.perf_counter() - t_u0

                    obs, state, last_info = next_obs, next_state, info
                    if done or (max_steps_budget is not None and total_env_steps >= max_steps_budget):
                        break

                is_term = bool(last_info.get("terminated", False))
                budget_end = max_steps_budget is not None and total_env_steps >= max_steps_budget
                do_upd = (ep % cfg.mappo.rollout_episodes == 0) or (ep == max_eps) or budget_end
                _sync_cuda_dev(agent.device)
                t_u0 = time.perf_counter()
                if algo == "mappo":
                    agent.buffer.finish_episode(last_value=0.0 if is_term else agent.get_value(state), terminated=is_term)
                    if do_upd:
                        agent.buffer.compute_returns_and_advantages(gamma=cfg.mappo.gamma, gae_lambda=cfg.mappo.gae_lambda)
                        last_diag = agent.update(kl_stop_threshold=args.kl_stop_threshold)
                elif algo == "ippo":
                    agent.buffer.finish_episode(last_values_dict={j: 0.0 for j in range(env.num_uavs)} if is_term else agent.get_values(obs), terminated=is_term)
                    if do_upd:
                        agent.buffer.compute_returns_and_advantages(gamma=cfg.mappo.gamma, gae_lambda=cfg.mappo.gae_lambda)
                        last_diag = agent.update(kl_stop_threshold=args.kl_stop_threshold)
                elif algo == "cppo":
                    agent.buffer.finish_episode(last_value=0.0 if is_term else agent.get_value(state), terminated=is_term)
                    if do_upd:
                        agent.buffer.compute_returns_and_advantages(gamma=cfg.mappo.gamma, gae_lambda=cfg.mappo.gae_lambda)
                        last_diag = agent.update(kl_stop_threshold=args.kl_stop_threshold)
                elif algo == "maddpg":
                    agent.noise_std = max(0.05, agent.noise_std * 0.995)
                _sync_cuda_dev(agent.device)
                ep_upd_s += time.perf_counter() - t_u0

                completed_episodes = ep
                stage_episodes += 1
                stage_eps_acc[stage_num] += 1

                run_val = (ep == start_ep + 1) or (ep == max_eps) or budget_end or (args.val_interval > 0 and ep % args.val_interval == 0)
                if run_val:
                    t_v0 = time.perf_counter()
                    curr_stage_idx, early_stopped = _run_validation(ep, stage_info, stage_episodes)
                    ep_val_s += time.perf_counter() - t_v0

                if ep % args.checkpoint_interval == 0 or ep == max_eps or budget_end or early_stopped:
                    t_io0 = time.perf_counter()
                    ckpt_extra = {"episode": ep, "total_env_steps": total_env_steps, "train_state": _build_train_state(ep)}
                    agent.save_checkpoint(os.path.join(ckpt_dir, f"ep_{ep}.pt"), extra_metadata=ckpt_extra)
                    agent.save_checkpoint(os.path.join(ckpt_dir, "latest_model.pt"), extra_metadata=ckpt_extra)
                    ep_io_s += time.perf_counter() - t_io0

                arr_steps = [s for s in env.first_arrival_steps.values() if s is not None]
                ep_wall_now = time.perf_counter()
                ep_dur_s = ep_wall_now - ep_t0
                wall_clock_sec = ep_wall_now - t_start
                row = {
                    "episode": ep,
                    "total_env_steps": total_env_steps,
                    "stage": stage_num,
                    "stage_steps": stage_steps_acc[stage_num],
                    "scenario_mode": mode,
                    "train_seed": train_seed,
                    "episode_reward": round(ep_reward, 4),
                    "episode_length": ep_steps,
                    "fleet_success": 1 if last_info.get("collision_free_fleet_success", False) else 0,
                    "fleet_arrived": 1 if last_info.get("fleet_arrived", False) else 0,
                    "physical_collision_free_success": 1 if last_info.get("physical_collision_free_fleet_success", False) else 0,
                    "arrival_rate": round(float(last_info.get("final_arrival_rate", 0.0)), 2),
                    "first_arrival_step_mean": round(float(np.mean(arr_steps)) if arr_steps else float(env.episode_length), 2),
                    "proposed_collisions": int(env.episode_proposed_collisions),
                    "prevented_collisions": int(ep_prev_cols),
                    "physical_collisions": int(ep_phys_cols),
                    "safety_margin_violations": int(ep_margin_viols),
                    "actual_collisions": int(env.episode_actual_collisions),
                    "actual_obstacle_collisions": int(ep_actual_obs_col),
                    "actual_peer_collisions": int(ep_actual_peer_col),
                    "velocity_limit_violations": int(ep_vel_viols),
                    "acceleration_limit_violations": int(ep_acc_viols),
                    "emergency_braking_events": int(ep_emerg_brake),
                    "interventions": int(env.episode_interventions),
                    "min_obstacle_clearance": round(ep_min_obs_c, 3),
                    "min_inter_uav_separation": round(ep_min_peer_d, 3),
                    "fleet_energy_to_goal": round(float(last_info.get("fleet_energy_to_goal", 0.0)), 2),
                    "fleet_path_length_to_goal": round(float(last_info.get("fleet_path_length_to_goal", 0.0)), 2),
                    "mean_smoothness": round(float(np.mean(list(env.cumulative_jerk_sum.values()))) / max(1, ep_steps), 4),
                    "mean_correction_norm": round(float(np.mean(corr_norms)) if corr_norms else 0.0, 4),
                    "actor_loss": round(float(last_diag.get("actor_loss", 0.0)), 5),
                    "critic_loss": round(float(last_diag.get("critic_loss", 0.0)), 5),
                    "explained_variance": round(float(last_diag.get("explained_variance", 0.0)), 4),
                    "entropy": round(float(last_diag.get("entropy", 0.0)), 4),
                    "approx_kl": round(float(last_diag.get("approx_kl", 0.0)), 5),
                    "clip_fraction": round(float(last_diag.get("clip_fraction", 0.0)), 4),
                    "actor_grad_norm": round(float(last_diag.get("actor_grad_norm", 0.0)), 4),
                    "critic_grad_norm": round(float(last_diag.get("critic_grad_norm", 0.0)), 4),
                    "last_val_episode": last_val_ep,
                    "val_fleet_success": round(last_val_metrics["clean_success"], 4),
                    "val_fleet_arrived": round(last_val_metrics["fleet_arrived"], 4),
                    "val_arrival_rate": round(last_val_metrics["arrival_rate"], 2),
                    "val_collision_rate": round(last_val_metrics["collision_rate"], 4),
                    "val_constraint_violation_rate": round(last_val_metrics["constraint_rate"], 4),
                    "val_mean_reward": round(last_val_metrics["mean_reward"], 4),
                    **{f"rew_{k}": round(v, 4) for k, v in rew_comp_acc.items()},
                    "wall_clock_sec": round(wall_clock_sec, 4),
                    "episode_duration_s": round(ep_dur_s, 4),
                    "env_time_s": round(ep_env_s, 4),
                    "inference_time_s": round(ep_inf_s, 4),
                    "update_time_s": round(ep_upd_s, 4),
                    "val_time_s": round(ep_val_s, 4),
                    "io_time_s": round(ep_io_s, 4),
                    "env_steps_per_sec": round(float(total_env_steps) / max(1e-6, wall_clock_sec), 2),
                }
                t_w0 = time.perf_counter()
                writer.writerow(row)
                ep_io_s += time.perf_counter() - t_w0
                if ep == 1 or ep % max(1, min(25, max_eps)) == 0 or ep == max_eps or budget_end or early_stopped:
                    print(
                        f"[Ep {ep:5d}] S{stage_num}({mode:12s}) Steps={total_env_steps} | R={ep_reward:7.2f} | "
                        f"CleanSucc={row['fleet_success']} Arr={row['arrival_rate']:5.1f}% Col={row['actual_collisions']} "
                        f"EV={row['explained_variance']:+.3f} ValCleanSR={last_val_metrics['clean_success']:.2f}"
                    )
                if early_stopped or budget_end:
                    break
        else:
            # Parallel Vectorized Rollout Loop (SyncVectorNavEnv or Windows-safe persistent SubprocVectorNavEnv)
            stage_info = CURRICULUM_STAGES[curr_stage_idx]
            init_modes = stage_info["modes"] if (args.curriculum or args.stage_override) else [str(args.scenario_mode)]
            init_ratio = float(stage_info["ratio"]) if (args.curriculum or args.stage_override) else 1.0
            init_stage = int(stage_info["stage"]) if (args.curriculum or args.stage_override) else 6
            vec_env = make_vec_env(
                cfg=cfg,
                policy_variant=policy,
                num_envs=num_envs,
                backend=args.vec_backend,
                base_seed=args.seed,
                stage_num=init_stage,
                modes=init_modes,
                curriculum_ratio=init_ratio,
                build_state=need_critic_state,
                ep_offset=start_ep,
            )
            rollout_steps = int(args.rollout_steps) if args.rollout_steps is not None else int(cfg.mappo.episode_length)
            last_val_marker = last_val_ep
            try:
                obs_b, state_b = vec_env.reset()
                while True:
                    if early_stopped:
                        break
                    if max_steps_budget is not None and total_env_steps >= max_steps_budget:
                        break
                    if max_steps_budget is None and completed_episodes >= max_eps:
                        break

                    roll_t0 = time.perf_counter()
                    roll_env_s = roll_inf_s = roll_upd_s = 0.0
                    pending_summaries: List[Dict[str, Any]] = []
                    steps_in_rollout = rollout_steps
                    if max_steps_budget is not None:
                        rem_steps = max(1, max_steps_budget - total_env_steps)
                        steps_in_rollout = min(rollout_steps, max(1, (rem_steps + num_envs - 1) // num_envs))

                    for _ in range(steps_in_rollout):
                        _sync_cuda_dev(agent.device)
                        t_i0 = time.perf_counter()
                        if algo == "ippo":
                            acts_b, lp_b = agent.select_actions_batch(obs_b, deterministic=False)
                            vals_b = agent.get_values_batch(obs_b)
                        elif algo == "cppo":
                            acts_b, lp_b = agent.select_actions_batch(state_b, deterministic=False)
                            vals_b = agent.get_values_batch(state_b)
                        elif algo == "maddpg":
                            acts_b = agent.select_actions_batch(obs_b, deterministic=False)
                        else:
                            acts_b, lp_b = agent.select_actions_batch(obs_b, deterministic=False)
                            vals_b = agent.get_values_batch(state_b)
                        _sync_cuda_dev(agent.device)
                        roll_inf_s += time.perf_counter() - t_i0

                        t_e0 = time.perf_counter()
                        nobs_b, nstate_b, rews_b, dones_b, terms_b, indiv_b, mask_b, trunc_boots, ep_summs = vec_env.step(acts_b)
                        roll_env_s += time.perf_counter() - t_e0

                        if algo == "ippo":
                            next_vals_b = np.zeros((num_envs, val_env.num_uavs), dtype=np.float32)
                            if trunc_boots:
                                t_obs_stack = np.stack([tb[1] for tb in trunc_boots], axis=0)
                                boot_v = agent.get_values_batch(t_obs_stack)
                                for k_idx, (e_idx, _, _) in enumerate(trunc_boots):
                                    next_vals_b[e_idx] = boot_v[k_idx]
                            agent.buffer.add_batch(obs_b, acts_b, lp_b, indiv_b, dones_b, vals_b, terms_b, next_vals_b, active_mask_arr=mask_b)
                        elif algo == "cppo":
                            next_vals_b = np.zeros((num_envs,), dtype=np.float32)
                            if trunc_boots:
                                t_state_stack = np.stack([tb[2] for tb in trunc_boots], axis=0)
                                boot_v = agent.get_values_batch(t_state_stack)
                                for k_idx, (e_idx, _, _) in enumerate(trunc_boots):
                                    next_vals_b[e_idx] = boot_v[k_idx]
                            agent.buffer.add_batch(state_b, acts_b, lp_b, rews_b, dones_b, vals_b, terms_b, next_vals_b, active_mask_arr=mask_b)
                        elif algo == "maddpg":
                            agent.buffer.add_batch(obs_b, state_b, acts_b, rews_b, nobs_b, nstate_b, dones_b, terms_b, active_mask_arr=mask_b)
                            if (total_env_steps + num_envs) % 4 == 0:
                                _sync_cuda_dev(agent.device)
                                t_u0 = time.perf_counter()
                                last_diag = agent.update()
                                _sync_cuda_dev(agent.device)
                                roll_upd_s += time.perf_counter() - t_u0
                        else:
                            next_vals_b = np.zeros((num_envs,), dtype=np.float32)
                            if trunc_boots:
                                t_state_stack = np.stack([tb[2] for tb in trunc_boots], axis=0)
                                boot_v = agent.get_values_batch(t_state_stack)
                                for k_idx, (e_idx, _, _) in enumerate(trunc_boots):
                                    next_vals_b[e_idx] = boot_v[k_idx]
                            agent.buffer.add_batch(obs_b, state_b, acts_b, lp_b, rews_b, dones_b, vals_b, terms_b, next_vals_b, active_mask_arr=mask_b)

                        total_env_steps += num_envs
                        for summ in ep_summs:
                            st_id = int(summ["stage"])
                            stage_steps_acc[st_id] += int(summ["episode_length"])
                            stage_eps_acc[st_id] += 1
                            stage_episodes += 1
                            pending_summaries.append(summ)

                        obs_b, state_b = nobs_b, nstate_b
                        if (max_steps_budget is not None and total_env_steps >= max_steps_budget) or (max_steps_budget is None and (completed_episodes + len(pending_summaries)) >= max_eps):
                            break

                    # Compute exact GAE over (T, E) rollout batch & update PPO policies
                    _sync_cuda_dev(agent.device)
                    t_u0 = time.perf_counter()
                    if algo == "ippo":
                        last_vb = agent.get_values_batch(obs_b)
                        agent.buffer.compute_returns_and_advantages(last_values=last_vb, gamma=cfg.mappo.gamma, gae_lambda=cfg.mappo.gae_lambda)
                        last_diag = agent.update(kl_stop_threshold=args.kl_stop_threshold)
                    elif algo in ("mappo", "cppo"):
                        last_vb = agent.get_values_batch(state_b)
                        agent.buffer.compute_returns_and_advantages(last_value=last_vb, gamma=cfg.mappo.gamma, gae_lambda=cfg.mappo.gae_lambda)
                        last_diag = agent.update(kl_stop_threshold=args.kl_stop_threshold)
                    elif algo == "maddpg":
                        agent.noise_std = max(0.05, agent.noise_std * 0.995)
                    _sync_cuda_dev(agent.device)
                    roll_upd_s += time.perf_counter() - t_u0

                    # Log completed episodes & trigger validation / curriculum / checkpointing
                    n_pending = max(1, len(pending_summaries))
                    share_env_s = roll_env_s / n_pending
                    share_inf_s = roll_inf_s / n_pending
                    share_upd_s = roll_upd_s / n_pending
                    for summ in pending_summaries:
                        completed_episodes += 1
                        ep_idx = completed_episodes
                        ep_val_s = 0.0
                        ep_io_s = 0.0
                        if args.val_interval > 0 and (ep_idx == start_ep + 1 or (ep_idx - last_val_marker) >= args.val_interval or (max_steps_budget is None and ep_idx >= max_eps)):
                            t_v0 = time.perf_counter()
                            new_stage_idx, early_stopped = _run_validation(ep_idx, CURRICULUM_STAGES[curr_stage_idx], stage_episodes)
                            ep_val_s += time.perf_counter() - t_v0
                            last_val_marker = ep_idx
                            if new_stage_idx != curr_stage_idx:
                                curr_stage_idx = new_stage_idx
                                ns = CURRICULUM_STAGES[curr_stage_idx]
                                vec_env.set_schedule(ns["stage"], ns["modes"], ns["ratio"])

                        if args.curriculum and args.curriculum_schedule == "matched_fixed" and not args.stage_override:
                            frac = float(total_env_steps / max_steps_budget) if max_steps_budget else float((ep_idx - 1) / max(1, max_eps))
                            new_idx = min(len(CURRICULUM_STAGES) - 1, int(frac * len(CURRICULUM_STAGES)))
                            if new_idx != curr_stage_idx:
                                curr_stage_idx = new_idx
                                ns = CURRICULUM_STAGES[curr_stage_idx]
                                vec_env.set_schedule(ns["stage"], ns["modes"], ns["ratio"])

                        row = {
                            "episode": ep_idx,
                            "total_env_steps": total_env_steps,
                            "stage": summ["stage"],
                            "stage_steps": stage_steps_acc[int(summ["stage"])],
                            "scenario_mode": summ["scenario_mode"],
                            "train_seed": summ["train_seed"],
                            "episode_reward": summ["episode_reward"],
                            "episode_length": summ["episode_length"],
                            "fleet_success": summ["fleet_success"],
                            "fleet_arrived": summ["fleet_arrived"],
                            "physical_collision_free_success": summ["physical_collision_free_success"],
                            "arrival_rate": summ["arrival_rate"],
                            "first_arrival_step_mean": summ["first_arrival_step_mean"],
                            "proposed_collisions": summ["proposed_collisions"],
                            "prevented_collisions": summ["prevented_collisions"],
                            "physical_collisions": summ["physical_collisions"],
                            "safety_margin_violations": summ["safety_margin_violations"],
                            "actual_collisions": summ["actual_collisions"],
                            "actual_obstacle_collisions": summ["actual_obstacle_collisions"],
                            "actual_peer_collisions": summ["actual_peer_collisions"],
                            "velocity_limit_violations": summ["velocity_limit_violations"],
                            "acceleration_limit_violations": summ["acceleration_limit_violations"],
                            "emergency_braking_events": summ["emergency_braking_events"],
                            "interventions": summ["interventions"],
                            "min_obstacle_clearance": summ["min_obstacle_clearance"],
                            "min_inter_uav_separation": summ["min_inter_uav_separation"],
                            "fleet_energy_to_goal": summ["fleet_energy_to_goal"],
                            "fleet_path_length_to_goal": summ["fleet_path_length_to_goal"],
                            "mean_smoothness": summ["mean_smoothness"],
                            "mean_correction_norm": summ["mean_correction_norm"],
                            "actor_loss": round(float(last_diag.get("actor_loss", 0.0)), 5),
                            "critic_loss": round(float(last_diag.get("critic_loss", 0.0)), 5),
                            "explained_variance": round(float(last_diag.get("explained_variance", 0.0)), 4),
                            "entropy": round(float(last_diag.get("entropy", 0.0)), 4),
                            "approx_kl": round(float(last_diag.get("approx_kl", 0.0)), 5),
                            "clip_fraction": round(float(last_diag.get("clip_fraction", 0.0)), 4),
                            "actor_grad_norm": round(float(last_diag.get("actor_grad_norm", 0.0)), 4),
                            "critic_grad_norm": round(float(last_diag.get("critic_grad_norm", 0.0)), 4),
                            "last_val_episode": last_val_ep,
                            "val_fleet_success": round(last_val_metrics["clean_success"], 4),
                            "val_fleet_arrived": round(last_val_metrics["fleet_arrived"], 4),
                            "val_arrival_rate": round(last_val_metrics["arrival_rate"], 2),
                            "val_collision_rate": round(last_val_metrics["collision_rate"], 4),
                            "val_constraint_violation_rate": round(last_val_metrics["constraint_rate"], 4),
                            "val_mean_reward": round(last_val_metrics["mean_reward"], 4),
                            **{k: v for k, v in summ.items() if k.startswith("rew_")},
                            "wall_clock_sec": round(time.perf_counter() - t_start, 4),
                            "episode_duration_s": round(share_env_s + share_inf_s + share_upd_s + ep_val_s, 4),
                            "env_time_s": round(share_env_s, 4),
                            "inference_time_s": round(share_inf_s, 4),
                            "update_time_s": round(share_upd_s, 4),
                            "val_time_s": round(ep_val_s, 4),
                            "io_time_s": round(ep_io_s, 4),
                            "env_steps_per_sec": round(float(total_env_steps) / max(1e-6, time.perf_counter() - t_start), 2),
                        }
                        t_w0 = time.perf_counter()
                        writer.writerow(row)
                        ep_io_s += time.perf_counter() - t_w0
                        if ep_idx == 1 or ep_idx % max(1, min(25, max_eps)) == 0:
                            print(
                                f"[Ep {ep_idx:5d} | E={num_envs}] S{summ['stage']}({summ['scenario_mode']:12s}) "
                                f"Steps={total_env_steps} | R={summ['episode_reward']:7.2f} | "
                                f"CleanSucc={summ['fleet_success']} Col={summ['actual_collisions']} "
                                f"EV={row['explained_variance']:+.3f} ValCleanSR={last_val_metrics['clean_success']:.2f}"
                            )
                        if ep_idx % args.checkpoint_interval == 0:
                            ckpt_extra = {"episode": ep_idx, "total_env_steps": total_env_steps, "train_state": _build_train_state(ep_idx)}
                            agent.save_checkpoint(os.path.join(ckpt_dir, f"ep_{ep_idx}.pt"), extra_metadata=ckpt_extra)
                            agent.save_checkpoint(os.path.join(ckpt_dir, "latest_model.pt"), extra_metadata=ckpt_extra)
                        if early_stopped or (max_steps_budget is None and completed_episodes >= max_eps):
                            break

                # Always ensure final validation & checkpoint saved in vectorized mode
                if last_val_ep != completed_episodes or completed_episodes == 0:
                    _run_validation(completed_episodes, CURRICULUM_STAGES[curr_stage_idx], stage_episodes)
                final_extra = {"episode": completed_episodes, "total_env_steps": total_env_steps, "train_state": _build_train_state(completed_episodes)}
                agent.save_checkpoint(os.path.join(ckpt_dir, "latest_model.pt"), extra_metadata=final_extra)
                if not os.path.exists(os.path.join(ckpt_dir, "best_model.pt")):
                    agent.save_checkpoint(os.path.join(ckpt_dir, "best_model.pt"), extra_metadata=final_extra)
            finally:
                vec_env.close()

    elapsed = time.perf_counter() - t_start
    _, peak_mem_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    best_path = os.path.join(ckpt_dir, "best_model.pt")
    latest_path = os.path.join(ckpt_dir, "latest_model.pt")
    steps_per_s = float(total_env_steps) / max(1e-6, elapsed)
    samples_per_s = steps_per_s * float(val_env.num_uavs)

    manifest = {
        "schema_version": "nav_only_v1",
        **_git_provenance(),
        "args": vars(args),
        "config": asdict(cfg),
        "run_tag": run_tag,
        "budget_mode": "env_steps" if max_steps_budget is not None else "completed_episodes",
        "target_episodes": max_eps,
        "max_steps_budget": max_steps_budget,
        "completed_episodes": completed_episodes,
        "total_env_steps": total_env_steps,
        "total_agent_samples": total_env_steps * val_env.num_uavs,
        "elapsed_s": round(elapsed, 4),
        "env_steps_per_s": round(steps_per_s, 2),
        "agent_samples_per_s": round(samples_per_s, 2),
        "peak_memory_mb": round(peak_mem_bytes / 1048576.0, 3),
        "device": str(agent.device),
        "torch_threads": int(torch.get_num_threads()),
        "early_stopped": bool(early_stopped),
        "curriculum_stage_steps": stage_steps_acc,
        "curriculum_stage_episodes": stage_eps_acc,
        "best_val_clean_success": best_score[0],
        "final_val_metrics": last_val_metrics,
        "best_checkpoint": best_path,
        "best_checkpoint_sha256": _file_sha256(best_path),
        "latest_checkpoint": latest_path,
        "latest_checkpoint_sha256": _file_sha256(latest_path),
        "csv_path": csv_path,
    }
    with open(manifest_path, "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)

    print(
        f"[Train] Completed {completed_episodes} eps ({total_env_steps} steps) in {elapsed:.2f}s "
        f"({steps_per_s:.1f} env_steps/s, {samples_per_s:.1f} samples/s) -> {csv_path}"
    )
    print(f"[Train] Best checkpoint: {best_path} (sha256={str(manifest['best_checkpoint_sha256'])[:12]}...)")
    return {
        "csv_path": csv_path,
        "manifest_path": manifest_path,
        "best_checkpoint": best_path,
        "latest_checkpoint": latest_path,
        "elapsed_s": elapsed,
        "total_env_steps": total_env_steps,
        "env_steps_per_s": steps_per_s,
        "best_val_fleet_success": best_score[0],
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Navigation-Only Multi-UAV MARL Policies")
    p.add_argument("--algo", choices=["mappo", "ippo", "maddpg", "cppo"], default="mappo")
    p.add_argument("--policy", choices=["pure", "residual", "astar_residual", "hpa_residual"], default="hpa_residual")
    p.add_argument("--preset", choices=list(ENV_PRESETS.keys()), default="benchmark")
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--total_env_steps", type=int, default=None, help="Matched environment interaction budget")
    p.add_argument("--episode_length", type=int, default=160)
    p.add_argument("--num_envs", type=int, default=1, help="Parallel environments (1, 2, 4, 8, 16)")
    p.add_argument("--vec_backend", choices=["auto", "sync", "subproc"], default="auto")
    p.add_argument("--rollout_steps", type=int, default=None, help="Per-env horizon before PPO update when num_envs > 1")
    p.add_argument("--rollout_episodes", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--critic_hidden_dim", type=int, default=128)
    p.add_argument("--actor_lr", type=float, default=3e-4)
    p.add_argument("--critic_lr", type=float, default=1e-3)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae_lambda", type=float, default=0.95)
    p.add_argument("--clip_epsilon", type=float, default=0.2)
    p.add_argument("--entropy_coef", type=float, default=None, help="Defaults to 0.002 for residual policies, 0.01 for pure policies")
    p.add_argument("--ppo_epochs", type=int, default=4)
    p.add_argument("--kl_stop_threshold", type=float, default=0.025)
    p.add_argument("--planner", choices=["hpa", "astar"], default="hpa")
    p.add_argument("--region_size", type=float, default=25.0)
    p.add_argument("--voxel_res", type=float, default=5.0)
    p.add_argument("--sensing_radius", type=float, default=25.0)
    p.add_argument("--residual_weight", type=float, default=1.0)
    p.add_argument("--residual_max_ratio", type=float, default=0.35)
    p.add_argument("--reward_profile", choices=["minimal", "shaped"], default="shaped")
    p.add_argument("--reward_mode", choices=["route_independent", "corridor_ablation"], default="route_independent")
    p.add_argument("--reward_sharing", choices=["matched_team", "individual"], default="matched_team")
    p.add_argument("--normalize_values", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--bounded_gaussian", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--curriculum", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--curriculum_schedule", choices=["adaptive", "matched_fixed"], default="adaptive")
    p.add_argument("--stage_override", type=int, default=None, choices=[1, 2, 3, 4, 5, 6])
    p.add_argument("--scenario_mode", type=str, default="nav_general")
    p.add_argument("--num_uavs", type=int, default=4)
    p.add_argument("--allow_single_uav_diagnostic", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val_interval", type=int, default=50)
    p.add_argument("--val_episodes", type=int, default=8)
    p.add_argument("--early_stop", action="store_true")
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--target_success_rate", type=float, default=0.95)
    p.add_argument("--checkpoint_interval", type=int, default=100)
    p.add_argument("--torch_threads", type=int, default=None)
    p.add_argument("--resume_from", type=str, default=None)
    p.add_argument("--output_dir", type=str, default="results/nav_only")
    p.add_argument("--run_name", type=str, default=None)
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
