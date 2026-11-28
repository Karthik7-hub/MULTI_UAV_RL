"""Fair Multi-Seed Comparative Benchmark Suite for Navigation-Only Multi-UAV Systems.

Evaluates all 10 navigation methods under IDENTICAL seeds, obstacle layouts,
starts/destinations, 3D bounds, Zeng propulsion aerodynamics, and continuous safety
filtering:
  Classical: `astar`, `hpa`, `rrt_star`, `sapf`
  Pure RL  : `mappo_pure`, `ippo`, `maddpg`, `cppo`
  Hybrid   : `astar_mappo`, `hpa_mappo`

Outputs:
- Per-episode raw CSV (`benchmark_episodes.csv`)
- Mean / Std / 95% CI summary CSV across seeds (`benchmark_summary.csv`)
- Raw per-step, per-agent 3D trajectory trace CSV (`benchmark_trajectories.csv`)
- Verification of strict checkpoint compatibility (`IncompatibleCheckpointError`) unless
  `--allow_untrained_smoke` is explicitly passed for architecture smoke testing.
"""

import argparse
import csv
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from config import ENV_PRESETS, MasterConfig, get_preset_config
from env import AStarGuidedEnv, MultiUAVEnv
from models import (
    AStarBaseline,
    AStarORCABaseline,
    CPPOAgent,
    HPABaseline,
    HybridAStarMAPPONavigator,
    IncompatibleCheckpointError,
    IPPOAgent,
    MADDPGAgent,
    MAPPOAgent,
    RRTStarBaseline,
    SAPFBaseline,
)
from utils.device import set_global_seeds


PRIMARY_BENCHMARK_METHODS = [
    "astar",
    "hpa",
    "astar_orca",
    "ippo",
    "mappo_pure",
    "hpa_mappo",
]

ALL_BENCHMARK_METHODS = [
    "astar",
    "hpa",
    "astar_orca",
    "rrt_star",
    "sapf",
    "mappo_pure",
    "ippo",
    "maddpg",
    "cppo",
    "astar_mappo",
    "hpa_mappo",
]

METHOD_DISPLAY = {
    "astar": "Flat 3D A* + Pure Pursuit",
    "hpa": "Portal 3D HPA* + Pure Pursuit",
    "astar_orca": "3D A* + ORCA (Cooperative)",
    "rrt_star": "3D RRT* + Pure Pursuit",
    "sapf": "3D SAPF (APF)",
    "mappo_pure": "Pure MAPPO (CTDE)",
    "ippo": "IPPO (DTDE)",
    "maddpg": "MADDPG (Off-Policy)",
    "cppo": "CPPO (CTCE)",
    "astar_mappo": "Flat A* + MAPPO",
    "hpa_mappo": "Portal HPA* + MAPPO",
}


def _mean_std_ci(vals: List[float]) -> Tuple[float, float, float]:
    clean = [float(v) for v in vals if v is not None and not math.isnan(float(v))]
    if not clean:
        return float("nan"), float("nan"), float("nan")
    arr = np.asarray(clean, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    ci95 = float(1.96 * std / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return mean, std, ci95


def _load_or_init_agent(
    method: str,
    env: MultiUAVEnv,
    cfg: MasterConfig,
    ckpt_map: Dict[str, Optional[str]],
    allow_untrained_smoke: bool,
    device: str,
) -> Tuple[Any, bool]:
    """Loads strictly verified checkpoint for RL method or fails loudly if missing."""
    ckpt_path = ckpt_map.get(method)
    is_untrained = False

    if not ckpt_path or not os.path.exists(str(ckpt_path)):
        if not allow_untrained_smoke:
            raise FileNotFoundError(
                f"Missing checkpoint for RL method '{method}' (got path={ckpt_path!r}). "
                f"Provide --ckpt_{method} <path> or pass --allow_untrained_smoke for pipeline smoke testing."
            )
        is_untrained = True

    if method == "mappo_pure":
        agent = MAPPOAgent(
            obs_dim=env.obs_dim,
            state_dim=env.state_dim,
            num_uavs=env.num_uavs,
            hidden_dim=cfg.mappo.hidden_dim,
            critic_hidden_dim=cfg.mappo.critic_hidden_dim,
            v_max=cfg.physics.v_max,
            delta_t=cfg.physics.delta_t,
            policy_variant="pure",
            has_path_context=False,
            device=device,
        )
        if not is_untrained:
            agent.load_checkpoint(ckpt_path, actor_only=True, strict_variant=True)
        return agent, is_untrained

    if method == "ippo":
        agent = IPPOAgent(
            obs_dim=env.obs_dim,
            num_uavs=env.num_uavs,
            hidden_dim=cfg.mappo.hidden_dim,
            critic_hidden_dim=cfg.mappo.critic_hidden_dim,
            v_max=cfg.physics.v_max,
            delta_t=cfg.physics.delta_t,
            device=device,
        )
        if not is_untrained:
            agent.load_checkpoint(ckpt_path, actor_only=True)
        return agent, is_untrained

    if method == "maddpg":
        agent = MADDPGAgent(
            obs_dim=env.obs_dim,
            state_dim=env.state_dim,
            num_uavs=env.num_uavs,
            hidden_dim=cfg.mappo.hidden_dim,
            critic_hidden_dim=cfg.mappo.critic_hidden_dim,
            v_max=cfg.physics.v_max,
            delta_t=cfg.physics.delta_t,
            device=device,
        )
        if not is_untrained:
            agent.load_checkpoint(ckpt_path, actor_only=True)
        return agent, is_untrained

    if method == "cppo":
        agent = CPPOAgent(
            state_dim=env.state_dim,
            num_uavs=env.num_uavs,
            hidden_dim=cfg.mappo.hidden_dim,
            critic_hidden_dim=cfg.mappo.critic_hidden_dim,
            v_max=cfg.physics.v_max,
            delta_t=cfg.physics.delta_t,
            device=device,
        )
        if not is_untrained:
            agent.load_checkpoint(ckpt_path, actor_only=True)
        return agent, is_untrained

    if method in ("astar_mappo", "hpa_mappo"):
        variant = "astar_residual" if method == "astar_mappo" else "hpa_residual"
        agent = MAPPOAgent(
            obs_dim=env.obs_dim,
            state_dim=env.state_dim,
            num_uavs=env.num_uavs,
            hidden_dim=cfg.mappo.hidden_dim,
            critic_hidden_dim=cfg.mappo.critic_hidden_dim,
            v_max=cfg.physics.v_max,
            delta_t=cfg.physics.delta_t,
            policy_variant=variant,
            action_scale=cfg.perception.residual_max_ratio,
            has_path_context=True,
            device=device,
        )
        if not is_untrained:
            agent.load_checkpoint(ckpt_path, actor_only=True, strict_variant=True)
        return agent, is_untrained

    raise ValueError(f"Unsupported RL method {method!r}")


def run_benchmark(args: argparse.Namespace) -> Tuple[str, str, str]:
    set_global_seeds(args.base_seed)
    os.makedirs(args.output_dir, exist_ok=True)
    bench_dir = os.path.join(args.output_dir, "benchmarks")
    os.makedirs(bench_dir, exist_ok=True)

    ckpt_map = {
        "mappo_pure": args.ckpt_mappo_pure,
        "ippo": args.ckpt_ippo,
        "maddpg": args.ckpt_maddpg,
        "cppo": args.ckpt_cppo,
        "astar_mappo": args.ckpt_astar_mappo,
        "hpa_mappo": args.ckpt_hpa_mappo,
    }

    test_seeds = [int(args.base_seed) + i * 7 for i in range(int(args.num_episodes))]
    ep_rows: List[Dict[str, Any]] = []
    traj_rows: List[Dict[str, Any]] = []

    for method in args.methods:
        cfg = get_preset_config(args.preset)
        cfg.physics.num_uavs = int(args.num_uavs)
        cfg.perception.allow_single_uav_diagnostic = bool(args.allow_single_uav_diagnostic)
        cfg.perception.sensing_radius = float(args.sensing_radius)
        cfg.perception.residual_weight = float(args.residual_weight)
        cfg.perception.residual_max_ratio = float(args.residual_max_ratio)
        cfg.planner.region_size = float(args.region_size)
        cfg.planner.voxel_resolution = float(args.voxel_res)
        cfg.mappo.episode_length = int(args.episode_length)
        cfg.mappo.hidden_dim = int(args.hidden_dim)
        cfg.mappo.critic_hidden_dim = int(args.critic_hidden_dim)

        if method in ("astar_mappo", "hpa_mappo"):
            ptype = "hpa" if method == "hpa_mappo" else "astar"
            cfg.planner.planner_type = ptype
            env = AStarGuidedEnv(cfg=cfg, planner_type=ptype, residual_weight=args.residual_weight)
        else:
            env = MultiUAVEnv(cfg=cfg, has_path_context=False)

        agent_or_base: Any = None
        is_untrained = False
        if method == "astar":
            agent_or_base = AStarBaseline(env, planner_type="astar")
        elif method == "hpa":
            agent_or_base = HPABaseline(env)
        elif method == "astar_orca":
            agent_or_base = AStarORCABaseline(env)
        elif method == "rrt_star":
            agent_or_base = RRTStarBaseline(env)
        elif method == "sapf":
            agent_or_base = SAPFBaseline(env)
        else:
            agent_or_base, is_untrained = _load_or_init_agent(
                method, env, cfg, ckpt_map, args.allow_untrained_smoke, args.device
            )

        label = METHOD_DISPLAY.get(method, method) + (" (Untrained Smoke)" if is_untrained else "")
        print(f"[Benchmark] Evaluating {label} on preset={args.preset} ({len(test_seeds)} seeds)...")

        for ep_idx, ep_seed in enumerate(test_seeds):
            t_reset0 = time.perf_counter()
            obs, state = env.reset(seed=ep_seed, scenario_mode=args.scenario_mode)
            if method in ("astar", "hpa", "astar_orca", "rrt_star", "sapf"):
                agent_or_base.reset()
            reset_ms = (time.perf_counter() - t_reset0) * 1000.0

            # Log initial positions at step 0 cleanly for first two test episodes
            if ep_idx < args.save_traj_episodes:
                for j in range(env.num_uavs):
                    traj_rows.append({
                        "method": method,
                        "preset": args.preset,
                        "scenario_mode": args.scenario_mode,
                        "episode_seed": ep_seed,
                        "step": 0,
                        "uav_id": j,
                        "x": round(float(env.positions[j][0]), 4),
                        "y": round(float(env.positions[j][1]), 4),
                        "z": round(float(env.positions[j][2]), 4),
                        "goal_x": round(float(env.stations[j][0]), 4),
                        "goal_y": round(float(env.stations[j][1]), 4),
                        "goal_z": round(float(env.stations[j][2]), 4),
                        "arrived": 0,
                    })

            ep_obs_cols = 0
            ep_peer_cols = 0
            ep_min_obs_c = 50.0
            ep_min_peer_d = 100.0
            inf_times_ms: List[float] = []
            last_info: Dict[str, Any] = {}

            for step_idx in range(env.episode_length):
                t_inf0 = time.perf_counter()
                if method in ("astar", "hpa", "astar_orca", "rrt_star", "sapf"):
                    actions = agent_or_base.select_actions(obs)
                elif method == "cppo":
                    actions, _, _ = agent_or_base.select_actions(state, deterministic=True)
                elif method == "maddpg":
                    actions = agent_or_base.select_actions(obs, deterministic=True)
                else:
                    actions, _ = agent_or_base.select_actions(obs, deterministic=True)
                inf_ms = (time.perf_counter() - t_inf0) * 1000.0
                inf_times_ms.append(inf_ms)

                obs, state, _, done, last_info = env.step(actions)
                ep_obs_cols += int(last_info.get("actual_obstacle_collisions", 0))
                ep_peer_cols += int(last_info.get("actual_peer_collisions", 0))
                ep_min_obs_c = min(ep_min_obs_c, float(last_info.get("min_obstacle_clearance", 50.0)))
                ep_min_peer_d = min(ep_min_peer_d, float(last_info.get("min_inter_uav_separation", 100.0)))

                if ep_idx < args.save_traj_episodes:
                    for j in range(env.num_uavs):
                        traj_rows.append({
                            "method": method,
                            "preset": args.preset,
                            "scenario_mode": args.scenario_mode,
                            "episode_seed": ep_seed,
                            "step": step_idx + 1,
                            "uav_id": j,
                            "x": round(float(env.positions[j][0]), 4),
                            "y": round(float(env.positions[j][1]), 4),
                            "z": round(float(env.positions[j][2]), 4),
                            "goal_x": round(float(env.stations[j][0]), 4),
                            "goal_y": round(float(env.stations[j][1]), 4),
                            "goal_z": round(float(env.stations[j][2]), 4),
                            "arrived": 1 if env.arrived_flags[j] else 0,
                        })

                if done:
                    break

            # Global planning & expansion telemetry
            if isinstance(env, AStarGuidedEnv):
                plan_ms = float(sum(env.planning_times_ms.values()))
                planned_len = float(sum(env.planned_path_lengths.values()))
                abs_exp = int(sum(env.abstract_expansions.values()))
                fine_exp = int(sum(env.fine_expansions.values()))
                replan_cnt = int(sum(env.replanning_counts.values()))
                fb_rate = 100.0 if any(env.planning_fallbacks.values()) else 0.0
            elif method in ("astar", "hpa", "astar_orca"):
                plan_ms = float(sum(agent_or_base.planning_times_ms.values()))
                planned_len = float(sum(agent_or_base.planned_path_lengths.values()))
                abs_exp = int(sum(agent_or_base.abstract_expansions.values()))
                fine_exp = int(sum(agent_or_base.fine_expansions.values()))
                replan_cnt = int(sum(agent_or_base.replanning_counts.values()))
                fb_rate = 100.0 if any(agent_or_base.planning_fallbacks.values()) else 0.0
            elif method == "rrt_star":
                plan_ms = float(sum(agent_or_base.planning_times.values()))
                planned_len = float(
                    sum(
                        sum(np.linalg.norm(b - a) for a, b in zip(p, p[1:]))
                        for p in agent_or_base.cached_paths.values()
                        if p and len(p) >= 2
                    )
                )
                abs_exp = 0
                fine_exp = int(sum(agent_or_base.node_expansions.values()))
                replan_cnt = int(sum(agent_or_base.replanning_counts.values()))
                fb_rate = 0.0
            elif method == "sapf":
                plan_ms = 0.0
                planned_len = 0.0
                abs_exp = 0
                fine_exp = 0
                replan_cnt = 0
                fb_rate = 0.0
            else:
                plan_ms = 0.0
                planned_len = 0.0
                abs_exp = 0
                fine_exp = 0
                replan_cnt = 0
                fb_rate = 0.0

            exec_len = float(sum(env.total_path_length.values()))
            straight_len = float(sum(np.linalg.norm(env.stations[j] - env.start_positions[j]) for j in range(env.num_uavs)))
            path_ratio = (exec_len / planned_len) if planned_len > 1e-4 else float("nan")
            detour_ratio = exec_len / max(1e-4, straight_len)

            arr_steps = [s for s in env.first_arrival_steps.values() if s is not None]
            mean_arr_t = float(np.mean(arr_steps)) * cfg.physics.delta_t if arr_steps else float("nan")
            mean_smooth = float(np.mean(list(env.cumulative_jerk_sum.values()))) / max(1, env.current_step)
            fleet_energy_j = float(sum(env.cumulative_prop_energy.values()))
            energy_goal_j = float(sum(env.energy_to_goal.values()))

            ep_rows.append({
                "method": method,
                "label": label,
                "preset": args.preset,
                "scenario_mode": args.scenario_mode,
                "episode_seed": ep_seed,
                "fleet_success_pct": 100.0 if last_info.get("fleet_mission_success", False) else 0.0,
                "individual_arrival_pct": round(float(last_info.get("final_arrival_rate", 0.0)), 2),
                "mean_arrival_time_s": round(mean_arr_t, 3) if not math.isnan(mean_arr_t) else "",
                "actual_obstacle_collisions": ep_obs_cols,
                "actual_peer_collisions": ep_peer_cols,
                "actual_collisions": ep_obs_cols + ep_peer_cols,
                "proposed_collisions": int(env.episode_proposed_collisions),
                "safety_interventions": int(env.episode_interventions),
                "min_obstacle_clearance_m": round(ep_min_obs_c, 3),
                "min_inter_uav_separation_m": round(ep_min_peer_d, 3),
                "planned_path_length_m": round(planned_len, 2),
                "executed_path_length_m": round(exec_len, 2),
                "path_length_ratio": round(path_ratio, 4) if not math.isnan(path_ratio) else "",
                "detour_ratio": round(detour_ratio, 4),
                "fleet_propulsion_energy_j": round(fleet_energy_j, 2),
                "energy_to_goal_j": round(energy_goal_j, 2),
                "trajectory_smoothness": round(mean_smooth, 4),
                "global_planning_time_ms": round(plan_ms if plan_ms > 0 else reset_ms * 0.0, 3),
                "local_inference_time_ms": round(float(np.mean(inf_times_ms)) if inf_times_ms else 0.0, 4),
                "abstract_expansions": abs_exp,
                "fine_expansions": fine_exp,
                "replanning_count": replan_cnt,
                "fallback_pct": fb_rate,
                "steps": int(env.current_step),
            })

    ep_csv = os.path.join(bench_dir, "benchmark_episodes.csv")
    sum_csv = os.path.join(bench_dir, "benchmark_summary.csv")
    traj_csv = os.path.join(bench_dir, "benchmark_trajectories.csv")

    if ep_rows:
        with open(ep_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(ep_rows[0].keys()))
            w.writeheader()
            w.writerows(ep_rows)

    if traj_rows:
        with open(traj_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(traj_rows[0].keys()))
            w.writeheader()
            w.writerows(traj_rows)

    metric_keys = [
        "fleet_success_pct",
        "individual_arrival_pct",
        "mean_arrival_time_s",
        "actual_obstacle_collisions",
        "actual_peer_collisions",
        "actual_collisions",
        "proposed_collisions",
        "safety_interventions",
        "min_obstacle_clearance_m",
        "min_inter_uav_separation_m",
        "planned_path_length_m",
        "executed_path_length_m",
        "path_length_ratio",
        "detour_ratio",
        "fleet_propulsion_energy_j",
        "energy_to_goal_j",
        "trajectory_smoothness",
        "global_planning_time_ms",
        "local_inference_time_ms",
        "abstract_expansions",
        "fine_expansions",
        "replanning_count",
        "fallback_pct",
    ]
    summary_rows: List[Dict[str, Any]] = []
    for method in args.methods:
        sub = [r for r in ep_rows if r["method"] == method]
        if not sub:
            continue
        row: Dict[str, Any] = {
            "method": method,
            "label": sub[0]["label"],
            "preset": args.preset,
            "scenario_mode": args.scenario_mode,
            "n_episodes": len(sub),
        }
        for mk in metric_keys:
            vals = [float(r[mk]) for r in sub if r[mk] != ""]
            m, s, ci = _mean_std_ci(vals)
            row[f"{mk}_mean"] = round(m, 4) if not math.isnan(m) else ""
            row[f"{mk}_std"] = round(s, 4) if not math.isnan(s) else ""
            row[f"{mk}_ci95"] = round(ci, 4) if not math.isnan(ci) else ""
        summary_rows.append(row)

    if summary_rows:
        with open(sum_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)

        print("\n" + "=" * 88)
        print(f" BENCHMARK SUMMARY ({args.preset} / {args.scenario_mode}, n={args.num_episodes} seeds)")
        print("=" * 88)
        print(f" {'Method':<30s} | {'Fleet%':>7s} | {'Arr%':>6s} | {'Cols':>5s} | {'MinC(m)':>7s} | {'Len(m)':>7s} | {'E(kJ)':>7s} | {'Plan(ms)':>8s}")
        print("-" * 88)
        for r in summary_rows:
            ekj = float(r["fleet_propulsion_energy_j_mean"]) / 1000.0
            print(
                f" {r['label']:<30.30s} | {r['fleet_success_pct_mean']:7.1f} | "
                f"{r['individual_arrival_pct_mean']:6.1f} | {r['actual_collisions_mean']:5.2f} | "
                f"{r['min_obstacle_clearance_m_mean']:7.2f} | {r['executed_path_length_m_mean']:7.1f} | "
                f"{ekj:7.2f} | {r['global_planning_time_ms_mean']:8.2f}"
            )
        print("=" * 88)

    return ep_csv, sum_csv, traj_csv


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fair Navigation-Only Multi-UAV Benchmark Evaluator")
    p.add_argument("--methods", nargs="+", choices=ALL_BENCHMARK_METHODS, default=PRIMARY_BENCHMARK_METHODS)
    p.add_argument("--preset", choices=list(ENV_PRESETS.keys()), default="benchmark")
    p.add_argument("--scenario_mode", type=str, default="default")
    p.add_argument("--num_episodes", type=int, default=10)
    p.add_argument("--episode_length", type=int, default=160)
    p.add_argument("--base_seed", type=int, default=90000)
    p.add_argument("--num_uavs", type=int, default=4)
    p.add_argument("--allow_single_uav_diagnostic", action="store_true")
    p.add_argument("--region_size", type=float, default=25.0)
    p.add_argument("--voxel_res", type=float, default=5.0)
    p.add_argument("--sensing_radius", type=float, default=25.0)
    p.add_argument("--residual_weight", type=float, default=1.0)
    p.add_argument("--residual_max_ratio", type=float, default=0.35)
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--critic_hidden_dim", type=int, default=128)
    p.add_argument("--save_traj_episodes", type=int, default=2)
    p.add_argument("--ckpt_mappo_pure", type=str, default=None)
    p.add_argument("--ckpt_ippo", type=str, default=None)
    p.add_argument("--ckpt_maddpg", type=str, default=None)
    p.add_argument("--ckpt_cppo", type=str, default=None)
    p.add_argument("--ckpt_astar_mappo", type=str, default=None)
    p.add_argument("--ckpt_hpa_mappo", type=str, default=None)
    p.add_argument("--allow_untrained_smoke", action="store_true")
    p.add_argument("--output_dir", type=str, default="results/nav_only")
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args(argv)


if __name__ == "__main__":
    run_benchmark(parse_args())
