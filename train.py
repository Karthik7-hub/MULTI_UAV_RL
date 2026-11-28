"""Navigation-Only Multi-UAV MARL Training Pipeline.

Supports:
- Algorithms: `mappo` (CTDE), `ippo` (DTDE), `maddpg` (Off-policy), `cppo` (CTCE)
- Policy variants: `pure`, `residual`, `astar_residual`, `hpa_residual`
- Simultaneous 4-UAV training (plus `--num_uavs 1 --allow_single_uav_diagnostic` Stage-1 debugging)
- Multi-episode rollouts (`--rollout_episodes`, exact per-episode GAE + truncation bootstrap)
- Validation-gated 6-stage navigation curriculum (`--curriculum` / `--no-curriculum`)
- Full per-component reward + PPO/critic/gradient diagnostics CSV logging
- Strict navigation-only checkpoint metadata (`results/nav_only/...` default quarantine)
"""

import argparse
import csv
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from config import ENV_PRESETS, MasterConfig, get_preset_config
from env import AStarGuidedEnv, MultiUAVEnv
from models import (
    CPPOAgent,
    IPPOAgent,
    MADDPGAgent,
    MAPPOAgent,
    SAPFNavigator,
)
from utils.device import DeviceManager, set_global_seeds


CURRICULUM_STAGES = [
    {"stage": 1, "name": "obstacle_free", "modes": ["obstacle_free"], "ratio": 1.00, "min_eps": 25, "gate_sr": 0.75},
    {"stage": 2, "name": "single_obstacle", "modes": ["single_obstacle"], "ratio": 1.00, "min_eps": 30, "gate_sr": 0.70},
    {"stage": 3, "name": "four_obstacles", "modes": ["sparse"], "ratio": 1.00, "min_eps": 40, "gate_sr": 0.65},
    {
        "stage": 4,
        "name": "corridor_bottleneck",
        "modes": ["corridor", "opposing", "bottleneck"],
        "ratio": 1.00,
        "min_eps": 55,
        "gate_sr": 0.60,
    },
    {"stage": 5, "name": "eight_obstacles", "modes": ["eight_obstacles"], "ratio": 1.00, "min_eps": 70, "gate_sr": 0.55},
    {
        "stage": 6,
        "name": "twenty_and_unseen",
        "modes": ["dense", "default", "nav_general", "unseen"],
        "ratio": 1.00,
        "min_eps": 999999,
        "gate_sr": 1.01,
    },
]

CSV_COLUMNS = [
    "episode",
    "total_env_steps",
    "stage",
    "scenario_mode",
    "train_seed",
    "episode_reward",
    "episode_length",
    "fleet_success",
    "arrival_rate",
    "first_arrival_step_mean",
    "proposed_collisions",
    "actual_collisions",
    "actual_obstacle_collisions",
    "actual_peer_collisions",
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
    "val_fleet_success",
    "val_arrival_rate",
    "val_collision_rate",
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
]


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

    cfg.mappo.hidden_dim = int(args.hidden_dim)
    cfg.mappo.critic_hidden_dim = int(args.critic_hidden_dim)
    cfg.mappo.actor_lr = float(args.actor_lr)
    cfg.mappo.critic_lr = float(args.critic_lr)
    cfg.mappo.gamma = float(args.gamma)
    cfg.mappo.gae_lambda = float(args.gae_lambda)
    cfg.mappo.clip_epsilon = float(args.clip_epsilon)
    cfg.mappo.entropy_coef = float(args.entropy_coef)
    cfg.mappo.ppo_epochs = int(args.ppo_epochs)
    cfg.mappo.batch_size = int(args.batch_size)
    cfg.mappo.rollout_episodes = int(args.rollout_episodes)
    cfg.mappo.normalize_values = bool(args.normalize_values)
    cfg.mappo.num_episodes = int(args.episodes)
    cfg.mappo.episode_length = int(args.episode_length)
    return cfg


def create_env(cfg: MasterConfig, policy_variant: str) -> MultiUAVEnv:
    if policy_variant in ("hpa_residual", "astar_residual"):
        planner_type = "hpa" if policy_variant == "hpa_residual" else "astar"
        return AStarGuidedEnv(cfg=cfg, planner_type=planner_type)
    return MultiUAVEnv(cfg=cfg, has_path_context=False)


def create_agent(args: argparse.Namespace, cfg: MasterConfig, env: MultiUAVEnv) -> Any:
    algo = str(args.algo).lower()
    policy = str(args.policy).lower()
    if policy in ("hpa_residual", "astar_residual"):
        action_scale = float(cfg.perception.residual_max_ratio)
    else:
        action_scale = 1.0

    if algo == "mappo":
        return MAPPOAgent(
            obs_dim=env.obs_dim,
            state_dim=env.state_dim,
            num_uavs=env.num_uavs,
            hidden_dim=cfg.mappo.hidden_dim,
            critic_hidden_dim=cfg.mappo.critic_hidden_dim,
            v_max=cfg.physics.v_max,
            delta_t=cfg.physics.delta_t,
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
            device=args.device,
        )
    if algo == "ippo":
        return IPPOAgent(
            obs_dim=env.obs_dim,
            num_uavs=env.num_uavs,
            hidden_dim=cfg.mappo.hidden_dim,
            critic_hidden_dim=cfg.mappo.critic_hidden_dim,
            v_max=cfg.physics.v_max,
            delta_t=cfg.physics.delta_t,
            actor_lr=cfg.mappo.actor_lr,
            critic_lr=cfg.mappo.critic_lr,
            gamma=cfg.mappo.gamma,
            gae_lambda=cfg.mappo.gae_lambda,
            clip_epsilon=cfg.mappo.clip_epsilon,
            entropy_coef=cfg.mappo.entropy_coef,
            ppo_epochs=cfg.mappo.ppo_epochs,
            batch_size=cfg.mappo.batch_size,
            device=args.device,
        )
    if algo == "cppo":
        return CPPOAgent(
            state_dim=env.state_dim,
            num_uavs=env.num_uavs,
            hidden_dim=cfg.mappo.hidden_dim,
            critic_hidden_dim=cfg.mappo.critic_hidden_dim,
            v_max=cfg.physics.v_max,
            delta_t=cfg.physics.delta_t,
            actor_lr=cfg.mappo.actor_lr,
            critic_lr=cfg.mappo.critic_lr,
            gamma=cfg.mappo.gamma,
            gae_lambda=cfg.mappo.gae_lambda,
            clip_epsilon=cfg.mappo.clip_epsilon,
            entropy_coef=cfg.mappo.entropy_coef,
            ppo_epochs=cfg.mappo.ppo_epochs,
            batch_size=cfg.mappo.batch_size,
            device=args.device,
        )
    if algo == "maddpg":
        return MADDPGAgent(
            obs_dim=env.obs_dim,
            state_dim=env.state_dim,
            num_uavs=env.num_uavs,
            hidden_dim=cfg.mappo.hidden_dim,
            critic_hidden_dim=cfg.mappo.critic_hidden_dim,
            v_max=cfg.physics.v_max,
            delta_t=cfg.physics.delta_t,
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
) -> Tuple[float, float, float, float]:
    """Evaluates deterministic policy on disjoint validation seeds without updating weights."""
    fleet_succs: List[float] = []
    arr_rates: List[float] = []
    col_rates: List[float] = []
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

        fleet_succs.append(1.0 if last_info.get("fleet_mission_success", False) else 0.0)
        arr_rates.append(float(last_info.get("final_arrival_rate", 0.0)))
        col_rates.append(1.0 if val_env.episode_actual_collisions > 0 else 0.0)
        ep_rewards.append(float(total_r))

    return (
        float(np.mean(fleet_succs)),
        float(np.mean(arr_rates)),
        float(np.mean(col_rates)),
        float(np.mean(ep_rewards)),
    )


def train(args: argparse.Namespace) -> Dict[str, Any]:
    set_global_seeds(args.seed)
    cfg = build_config_from_args(args)
    policy = str(args.policy).lower()
    algo = str(args.algo).lower()

    if policy == "hpa_residual":
        cfg.planner.planner_type = "hpa"
    elif policy == "astar_residual":
        cfg.planner.planner_type = "astar"

    env = create_env(cfg, policy)
    val_env = create_env(cfg, policy)
    agent = create_agent(args, cfg, env)

    if args.resume_from:
        agent.load_checkpoint(args.resume_from, actor_only=False)
        print(f"[Train] Resumed compatible checkpoint: {args.resume_from}")

    run_tag = args.run_name or f"{algo}_{policy}_{args.preset}_s{args.seed}"
    ckpt_dir = os.path.join(args.output_dir, "checkpoints", run_tag)
    log_dir = os.path.join(args.output_dir, "logs")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    csv_path = os.path.join(log_dir, f"{run_tag}_training.csv")
    meta_path = os.path.join(log_dir, f"{run_tag}_config.json")

    DeviceManager.print_diagnostics(
        agent.device,
        seed=args.seed,
        extra_config={
            "Algo / Policy": f"{algo.upper()} / {policy}",
            "Preset / UAVs": f"{args.preset} / {env.num_uavs}",
            "Obs / State Dim": f"{env.obs_dim} / {env.state_dim}",
            "Planner / Res": f"{cfg.planner.planner_type} / reg={cfg.planner.region_size}m vox={cfg.planner.voxel_resolution}m",
            "Sensing Radius": f"{cfg.perception.sensing_radius} m",
            "Residual Config": f"w={cfg.perception.residual_weight}, max_ratio={cfg.perception.residual_max_ratio}",
            "Reward Mode": cfg.rewards.reward_mode,
            "Curriculum": str(args.curriculum),
            "Rollout Eps": str(args.rollout_episodes),
            "Output Dir": args.output_dir,
        },
    )

    with open(meta_path, "w", encoding="utf-8") as mf:
        json.dump(vars(args), mf, indent=2)

    apf_nav = (
        SAPFNavigator(env.active_obstacles, d_safe=cfg.physics.d_safe, v_max=cfg.physics.v_max)
        if policy == "residual"
        else None
    )

    # Curriculum tracking
    curr_stage_idx = (args.stage_override - 1) if args.stage_override else (0 if args.curriculum else 5)
    stage_episodes = 0
    best_score: Tuple[float, float, float] = (-1.0, -1e9, -1e9)
    total_env_steps = 0
    last_diag: Dict[str, float] = {
        "actor_loss": 0.0,
        "critic_loss": 0.0,
        "explained_variance": 0.0,
        "entropy": 0.0,
        "approx_kl": 0.0,
        "clip_fraction": 0.0,
        "actor_grad_norm": 0.0,
        "critic_grad_norm": 0.0,
    }

    last_val_metrics = (0.0, 0.0, 0.0, 0.0)
    t_start = time.perf_counter()

    with open(csv_path, "w", newline="", encoding="utf-8") as csv_f:
        writer = csv.DictWriter(csv_f, fieldnames=CSV_COLUMNS)
        writer.writeheader()

        for ep in range(1, args.episodes + 1):
            stage_info = CURRICULUM_STAGES[curr_stage_idx]
            if args.curriculum or args.stage_override:
                mode = stage_info["modes"][(ep - 1) % len(stage_info["modes"])]
                curr_ratio = float(stage_info["ratio"])
                stage_num = int(stage_info["stage"])
            else:
                mode = str(args.scenario_mode)
                curr_ratio = 1.0
                stage_num = 6

            train_seed = int(args.seed) + ep * 13
            obs, state = env.reset(seed=train_seed, scenario_mode=mode, curriculum_ratio=curr_ratio)
            if apf_nav is not None:
                apf_nav.update_obstacles(env.active_obstacles)

            ep_reward = 0.0
            ep_steps = 0
            ep_min_obs_c = 50.0
            ep_min_peer_d = 100.0
            ep_actual_obs_col = 0
            ep_actual_peer_col = 0
            corr_norms: List[float] = []
            rew_comp_acc = {k: 0.0 for k in [
                "progress", "arrival", "fleet_arrival", "obstacle_collision", "peer_collision",
                "intervention", "near_obstacle", "near_peer", "boundary", "energy", "smoothness",
                "time", "path_progress", "deviation",
            ]}
            last_info: Dict[str, Any] = {}

            for _ in range(env.episode_length):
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

                env_actions = (
                    _compose_residual_apf_actions(env, act_dict, apf_nav, cfg.perception.residual_weight)
                    if policy == "residual"
                    else act_dict
                )

                next_obs, next_state, reward, done, info = env.step(env_actions)
                ep_reward += reward
                ep_steps += 1
                total_env_steps += 1
                ep_min_obs_c = min(ep_min_obs_c, float(info.get("min_obstacle_clearance", 50.0)))
                ep_min_peer_d = min(ep_min_peer_d, float(info.get("min_inter_uav_separation", 100.0)))
                ep_actual_obs_col += int(info.get("actual_obstacle_collisions", 0))
                ep_actual_peer_col += int(info.get("actual_peer_collisions", 0))

                for j in range(env.num_uavs):
                    corr_norms.append(float(np.linalg.norm(act_dict[j])))
                rc = info.get("reward_components", {})
                for k in rew_comp_acc:
                    rew_comp_acc[k] += float(rc.get(k, 0.0))

                if algo == "mappo":
                    agent.buffer.add(
                        obs,
                        state,
                        act_dict,
                        lp_dict,
                        reward,
                        done,
                        val_est,
                        terminated=info["terminated"],
                        was_arrived_dict=info.get("was_arrived"),
                    )
                elif algo == "ippo":
                    agent.buffer.add(
                        obs,
                        act_dict,
                        lp_dict,
                        info["individual_rewards"],
                        done,
                        val_dict,
                        terminated=info["terminated"],
                        active_mask_dict=info.get("was_arrived"),
                    )
                elif algo == "cppo":
                    agent.buffer.add(state, act_arr, lp_val, reward, done, val_est, terminated=info["terminated"])
                elif algo == "maddpg":
                    agent.buffer.add(obs, state, act_dict, reward, next_obs, next_state, done)
                    if total_env_steps % 4 == 0:
                        last_diag = agent.update()

                obs, state, last_info = next_obs, next_state, info
                if done:
                    break

            # Close episode boundary properly for exact per-episode GAE
            is_term = bool(last_info.get("terminated", False))
            if algo == "mappo":
                last_v = 0.0 if is_term else agent.get_value(state)
                agent.buffer.finish_episode(last_value=last_v, terminated=is_term)
                if ep % cfg.mappo.rollout_episodes == 0 or ep == args.episodes:
                    agent.buffer.compute_returns_and_advantages(gamma=cfg.mappo.gamma, gae_lambda=cfg.mappo.gae_lambda)
                    last_diag = agent.update()
            elif algo == "ippo":
                last_vs = {j: 0.0 for j in range(env.num_uavs)} if is_term else agent.get_values(obs)
                agent.buffer.finish_episode(last_values_dict=last_vs, terminated=is_term)
                if ep % cfg.mappo.rollout_episodes == 0 or ep == args.episodes:
                    agent.buffer.compute_returns_and_advantages(gamma=cfg.mappo.gamma, gae_lambda=cfg.mappo.gae_lambda)
                    last_diag = agent.update()
            elif algo == "cppo":
                last_v = 0.0 if is_term else agent.get_value(state)
                agent.buffer.finish_episode(last_value=last_v, terminated=is_term)
                if ep % cfg.mappo.rollout_episodes == 0 or ep == args.episodes:
                    agent.buffer.compute_returns_and_advantages(gamma=cfg.mappo.gamma, gae_lambda=cfg.mappo.gae_lambda)
                    last_diag = agent.update()
            elif algo == "maddpg":
                agent.noise_std = max(0.05, agent.noise_std * 0.995)

            stage_episodes += 1

            # Held-out validation & curriculum gating
            run_val = (ep == 1) or (ep == args.episodes) or (args.val_interval > 0 and ep % args.val_interval == 0)
            if run_val:
                # Gate stage progression on current stage scenarios cleanly
                if args.curriculum and not args.stage_override and curr_stage_idx < len(CURRICULUM_STAGES) - 1:
                    if stage_episodes >= stage_info["min_eps"]:
                        st_sr, _, _, _ = evaluate_held_out(
                            agent, algo, policy, val_env, args.seed + 1000, max(4, args.val_episodes // 2),
                            stage_info["modes"], curriculum_ratio=stage_info["ratio"],
                        )
                        if st_sr >= stage_info["gate_sr"]:
                            curr_stage_idx += 1
                            stage_episodes = 0
                            print(f"[Curriculum] Ep {ep}: stage {stage_num} validation SR={st_sr:.2f} -> Advancing to Stage {CURRICULUM_STAGES[curr_stage_idx]['stage']} ({CURRICULUM_STAGES[curr_stage_idx]['name']})")

                # Target held-out validation for honest best_model selection
                if args.preset == "empty":
                    val_modes = ["obstacle_free"]
                elif args.curriculum:
                    val_modes = ["default", "single_obstacle", "nav_general", "unseen"]
                else:
                    val_modes = [str(args.scenario_mode)]
                val_sr, val_ar, val_col, val_r = evaluate_held_out(
                    agent, algo, policy, val_env, args.seed, args.val_episodes, val_modes, curriculum_ratio=1.0
                )
                last_val_metrics = (val_sr, val_ar, val_col, val_r)
                score = (val_sr, -val_col, val_r)
                if score > best_score:
                    best_score = score
                    agent.save_checkpoint(
                        os.path.join(ckpt_dir, "best_model.pt"),
                        extra_metadata={
                            "episode": ep,
                            "val_fleet_success": val_sr,
                            "val_arrival_rate": val_ar,
                            "val_collision_rate": val_col,
                            "val_mean_reward": val_r,
                        },
                    )

            if ep % args.checkpoint_interval == 0 or ep == args.episodes:
                agent.save_checkpoint(os.path.join(ckpt_dir, f"ep_{ep}.pt"), extra_metadata={"episode": ep})
                agent.save_checkpoint(os.path.join(ckpt_dir, "latest_model.pt"), extra_metadata={"episode": ep})

            arr_steps = [s for s in env.first_arrival_steps.values() if s is not None]
            first_arr_mean = float(np.mean(arr_steps)) if arr_steps else float(env.episode_length)
            mean_smooth = float(np.mean(list(env.cumulative_jerk_sum.values()))) / max(1, ep_steps)

            row = {
                "episode": ep,
                "total_env_steps": total_env_steps,
                "stage": stage_num,
                "scenario_mode": mode,
                "train_seed": train_seed,
                "episode_reward": round(ep_reward, 4),
                "episode_length": ep_steps,
                "fleet_success": 1 if last_info.get("fleet_mission_success", False) else 0,
                "arrival_rate": round(float(last_info.get("final_arrival_rate", 0.0)), 2),
                "first_arrival_step_mean": round(first_arr_mean, 2),
                "proposed_collisions": int(env.episode_proposed_collisions),
                "actual_collisions": int(env.episode_actual_collisions),
                "actual_obstacle_collisions": int(ep_actual_obs_col),
                "actual_peer_collisions": int(ep_actual_peer_col),
                "interventions": int(env.episode_interventions),
                "min_obstacle_clearance": round(ep_min_obs_c, 3),
                "min_inter_uav_separation": round(ep_min_peer_d, 3),
                "fleet_energy_to_goal": round(float(last_info.get("fleet_energy_to_goal", 0.0)), 2),
                "fleet_path_length_to_goal": round(float(last_info.get("fleet_path_length_to_goal", 0.0)), 2),
                "mean_smoothness": round(mean_smooth, 4),
                "mean_correction_norm": round(float(np.mean(corr_norms)) if corr_norms else 0.0, 4),
                "actor_loss": round(float(last_diag.get("actor_loss", 0.0)), 5),
                "critic_loss": round(float(last_diag.get("critic_loss", 0.0)), 5),
                "explained_variance": round(float(last_diag.get("explained_variance", 0.0)), 4),
                "entropy": round(float(last_diag.get("entropy", 0.0)), 4),
                "approx_kl": round(float(last_diag.get("approx_kl", 0.0)), 5),
                "clip_fraction": round(float(last_diag.get("clip_fraction", 0.0)), 4),
                "actor_grad_norm": round(float(last_diag.get("actor_grad_norm", 0.0)), 4),
                "critic_grad_norm": round(float(last_diag.get("critic_grad_norm", 0.0)), 4),
                "val_fleet_success": round(last_val_metrics[0], 4),
                "val_arrival_rate": round(last_val_metrics[1], 2),
                "val_collision_rate": round(last_val_metrics[2], 4),
                "val_mean_reward": round(last_val_metrics[3], 4),
                "rew_progress": round(rew_comp_acc["progress"], 4),
                "rew_arrival": round(rew_comp_acc["arrival"], 4),
                "rew_fleet_arrival": round(rew_comp_acc["fleet_arrival"], 4),
                "rew_obstacle_collision": round(rew_comp_acc["obstacle_collision"], 4),
                "rew_peer_collision": round(rew_comp_acc["peer_collision"], 4),
                "rew_intervention": round(rew_comp_acc["intervention"], 4),
                "rew_near_obstacle": round(rew_comp_acc["near_obstacle"], 4),
                "rew_near_peer": round(rew_comp_acc["near_peer"], 4),
                "rew_boundary": round(rew_comp_acc["boundary"], 4),
                "rew_energy": round(rew_comp_acc["energy"], 4),
                "rew_smoothness": round(rew_comp_acc["smoothness"], 4),
                "rew_time": round(rew_comp_acc["time"], 4),
                "rew_path_progress": round(rew_comp_acc["path_progress"], 4),
                "rew_deviation": round(rew_comp_acc["deviation"], 4),
            }
            writer.writerow(row)

            if ep == 1 or ep % max(1, min(25, args.episodes)) == 0 or ep == args.episodes:
                print(
                    f"[Ep {ep:5d}/{args.episodes}] S{stage_num}({mode:12s}) | R={ep_reward:7.2f} | "
                    f"Succ={row['fleet_success']} Arr={row['arrival_rate']:5.1f}% Col={row['actual_collisions']} "
                    f"EV={row['explained_variance']:+.3f} ValSR={last_val_metrics[0]:.2f}"
                )

    elapsed = time.perf_counter() - t_start
    best_path = os.path.join(ckpt_dir, "best_model.pt")
    latest_path = os.path.join(ckpt_dir, "latest_model.pt")
    print(f"[Train] Completed {args.episodes} episodes in {elapsed:.1f}s -> CSV: {csv_path}")
    print(f"[Train] Best checkpoint: {best_path}")
    return {
        "csv_path": csv_path,
        "best_checkpoint": best_path,
        "latest_checkpoint": latest_path,
        "elapsed_s": elapsed,
        "best_val_fleet_success": best_score[0],
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Navigation-Only Multi-UAV MARL Policies")
    p.add_argument("--algo", choices=["mappo", "ippo", "maddpg", "cppo"], default="mappo")
    p.add_argument("--policy", choices=["pure", "residual", "astar_residual", "hpa_residual"], default="hpa_residual")
    p.add_argument("--preset", choices=list(ENV_PRESETS.keys()), default="benchmark")
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--episode_length", type=int, default=160)
    p.add_argument("--rollout_episodes", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--critic_hidden_dim", type=int, default=128)
    p.add_argument("--actor_lr", type=float, default=3e-4)
    p.add_argument("--critic_lr", type=float, default=1e-3)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae_lambda", type=float, default=0.95)
    p.add_argument("--clip_epsilon", type=float, default=0.2)
    p.add_argument("--entropy_coef", type=float, default=0.01)
    p.add_argument("--ppo_epochs", type=int, default=5)
    p.add_argument("--planner", choices=["hpa", "astar"], default="hpa")
    p.add_argument("--region_size", type=float, default=25.0)
    p.add_argument("--voxel_res", type=float, default=5.0)
    p.add_argument("--sensing_radius", type=float, default=25.0)
    p.add_argument("--residual_weight", type=float, default=1.0)
    p.add_argument("--residual_max_ratio", type=float, default=0.35)
    p.add_argument("--reward_profile", choices=["minimal", "shaped"], default="minimal")
    p.add_argument("--reward_mode", choices=["route_independent", "corridor_ablation"], default="route_independent")
    p.add_argument("--normalize_values", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--curriculum", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--stage_override", type=int, default=None, choices=[1, 2, 3, 4, 5, 6])
    p.add_argument("--scenario_mode", type=str, default="nav_general")
    p.add_argument("--num_uavs", type=int, default=4)
    p.add_argument("--allow_single_uav_diagnostic", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val_interval", type=int, default=25)
    p.add_argument("--val_episodes", type=int, default=8)
    p.add_argument("--checkpoint_interval", type=int, default=100)
    p.add_argument("--resume_from", type=str, default=None)
    p.add_argument("--output_dir", type=str, default="results/nav_only")
    p.add_argument("--run_name", type=str, default=None)
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
