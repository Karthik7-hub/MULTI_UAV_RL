"""Fair Multi-Seed Comparative Benchmark Suite for Navigation-Only Multi-UAV Systems.

Evaluates navigation methods under IDENTICAL seeds, obstacle layouts, starts/destinations,
3D bounds, Zeng propulsion aerodynamics, and continuous safety filtering:
  Classical: `astar`, `hpa`, `astar_orca`, `rrt_star`, `sapf`
  Pure RL  : `mappo_pure`, `ippo`, `maddpg`, `cppo`
  Hybrid   : `astar_mappo`, `hpa_mappo` (supports `--residual_mode trained|zero|random|untrained`)

Outputs (`<output_dir>/benchmarks/`):
- `benchmark_episodes.csv`: Per-episode raw metrics with full safety/kinematic/planner breakdown
- `benchmark_summary.csv`: Mean / Std / 95% CI + Success-Only efficiency + SPL + failure counts
- `benchmark_trajectories.csv`: Step-by-step per-agent 3D trajectory trace
- `benchmark_manifest.json`: Git commit, checkpoint SHA-256 hashes, seeds, config, and hardware metadata
"""

import argparse
from dataclasses import asdict
import csv
import hashlib
import json
import math
import os
import subprocess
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
    "astar_orca": "3D A* + ORCA (RVO2-3D)",
    "rrt_star": "3D RRT* + Pure Pursuit",
    "sapf": "3D SAPF (APF)",
    "mappo_pure": "Pure MAPPO (CTDE)",
    "ippo": "IPPO (DTDE)",
    "maddpg": "MADDPG (Off-Policy)",
    "cppo": "CPPO (CTCE)",
    "astar_mappo": "Flat A* + MAPPO",
    "hpa_mappo": "Portal HPA* + MAPPO",
}


def _file_sha256(path: Optional[str]) -> Optional[str]:
    if not path or not os.path.exists(str(path)):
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


BINOMIAL_RATE_KEYS = {
    "fleet_success_pct",
    "collision_free_fleet_success_pct",
    "fleet_arrived_pct",
    "physical_collision_free_success_pct",
    "collision_rate_pct",
    "physical_collision_rate_pct",
    "safety_margin_violation_rate_pct",
    "constraint_violation_rate_pct",
}


def _wilson_ci_pct(k_succ: int, n: int, z: float = 1.96) -> Tuple[float, float, float]:
    """Computes exact 95% Wilson score binomial confidence interval in percentage [0, 100]."""
    if n <= 0:
        return float("nan"), float("nan"), float("nan")
    p = float(k_succ) / float(n)
    denom = 1.0 + (z * z) / float(n)
    center = (p + (z * z) / (2.0 * float(n))) / denom
    radius = (z * math.sqrt((p * (1.0 - p) / float(n)) + (z * z) / (4.0 * float(n) * float(n)))) / denom
    low = max(0.0, center - radius) * 100.0
    high = min(1.0, center + radius) * 100.0
    return low, high, 0.5 * (high - low)


def _mean_std_ci(vals: List[float]) -> Tuple[float, float, float]:
    clean = [float(v) for v in vals if v is not None and not math.isnan(float(v))]
    if not clean:
        return float("nan"), float("nan"), float("nan")
    arr = np.asarray(clean, dtype=np.float64)
    m = float(arr.mean())
    if len(arr) < 2:
        return m, float("nan"), float("nan")
    s = float(arr.std(ddof=1))
    ci = 1.96 * s / math.sqrt(len(arr))
    return m, s, ci


def _load_or_init_agent(
    method: str,
    env: MultiUAVEnv,
    cfg: MasterConfig,
    ckpt_map: Dict[str, Optional[str]],
    allow_untrained_smoke: bool,
    residual_mode: str,
    device: str,
) -> Tuple[Any, str, Dict[str, Any]]:
    """Loads strictly verified checkpoint or returns explicit ablation controller + provenance metadata."""
    is_hybrid = method in ("astar_mappo", "hpa_mappo")
    if is_hybrid and residual_mode in ("zero", "random"):
        return residual_mode, residual_mode, {"checkpoint_path": None, "checkpoint_sha256": None, "train_seed": None, "train_env_steps": None}

    ckpt_path = ckpt_map.get(method)
    is_untrained = (is_hybrid and residual_mode == "untrained")

    if not is_untrained and (not ckpt_path or not os.path.exists(str(ckpt_path))):
        if not allow_untrained_smoke:
            raise FileNotFoundError(
                f"Missing checkpoint for RL method '{method}' (got path={ckpt_path!r}). "
                f"Provide --ckpt_{method} <path> or pass --allow_untrained_smoke for pipeline smoke testing."
            )
        is_untrained = True

    ckpt_meta: Dict[str, Any] = {
        "checkpoint_path": None if is_untrained else ckpt_path,
        "checkpoint_sha256": None if is_untrained else _file_sha256(ckpt_path),
        "train_seed": None,
        "train_env_steps": None,
        "train_episodes": None,
    }
    raw_ckpt: Dict[str, Any] = {}

    if method == "mappo_pure":
        agent = MAPPOAgent(
            obs_dim=env.obs_dim, state_dim=env.state_dim, num_uavs=env.num_uavs,
            hidden_dim=cfg.mappo.hidden_dim, critic_hidden_dim=cfg.mappo.critic_hidden_dim,
            v_max=cfg.physics.v_max, delta_t=cfg.physics.delta_t,
            d_safe=cfg.physics.d_safe, reach_tolerance=cfg.physics.reach_tolerance,
            sensing_radius=cfg.perception.sensing_radius,
            policy_variant="pure", action_scale=1.0, has_path_context=False,
            planner_type="none", region_size=cfg.planner.region_size,
            voxel_resolution=cfg.planner.voxel_resolution, device=device,
        )
        if not is_untrained:
            raw_ckpt = agent.load_checkpoint(ckpt_path, actor_only=True, strict_variant=True)
    elif method == "ippo":
        agent = IPPOAgent(
            obs_dim=env.obs_dim, num_uavs=env.num_uavs,
            hidden_dim=cfg.mappo.hidden_dim, critic_hidden_dim=cfg.mappo.critic_hidden_dim,
            v_max=cfg.physics.v_max, delta_t=cfg.physics.delta_t,
            d_safe=cfg.physics.d_safe, reach_tolerance=cfg.physics.reach_tolerance,
            sensing_radius=cfg.perception.sensing_radius, device=device,
        )
        if not is_untrained:
            raw_ckpt = agent.load_checkpoint(ckpt_path, actor_only=True)
    elif method == "maddpg":
        agent = MADDPGAgent(
            obs_dim=env.obs_dim, state_dim=env.state_dim, num_uavs=env.num_uavs,
            hidden_dim=cfg.mappo.hidden_dim, critic_hidden_dim=cfg.mappo.critic_hidden_dim,
            v_max=cfg.physics.v_max, delta_t=cfg.physics.delta_t,
            d_safe=cfg.physics.d_safe, reach_tolerance=cfg.physics.reach_tolerance,
            sensing_radius=cfg.perception.sensing_radius, device=device,
        )
        if not is_untrained:
            raw_ckpt = agent.load_checkpoint(ckpt_path, actor_only=True)
    elif method == "cppo":
        agent = CPPOAgent(
            state_dim=env.state_dim, num_uavs=env.num_uavs,
            hidden_dim=cfg.mappo.hidden_dim, critic_hidden_dim=cfg.mappo.critic_hidden_dim,
            v_max=cfg.physics.v_max, delta_t=cfg.physics.delta_t,
            d_safe=cfg.physics.d_safe, reach_tolerance=cfg.physics.reach_tolerance,
            sensing_radius=cfg.perception.sensing_radius, device=device,
        )
        if not is_untrained:
            raw_ckpt = agent.load_checkpoint(ckpt_path, actor_only=True)
    elif is_hybrid:
        variant = "astar_residual" if method == "astar_mappo" else "hpa_residual"
        ptype = "hpa" if method == "hpa_mappo" else "astar"
        agent = MAPPOAgent(
            obs_dim=env.obs_dim, state_dim=env.state_dim, num_uavs=env.num_uavs,
            hidden_dim=cfg.mappo.hidden_dim, critic_hidden_dim=cfg.mappo.critic_hidden_dim,
            v_max=cfg.physics.v_max, delta_t=cfg.physics.delta_t,
            d_safe=cfg.physics.d_safe, reach_tolerance=cfg.physics.reach_tolerance,
            sensing_radius=cfg.perception.sensing_radius,
            policy_variant=variant, action_scale=cfg.perception.residual_max_ratio,
            has_path_context=True, planner_type=ptype,
            region_size=cfg.planner.region_size, voxel_resolution=cfg.planner.voxel_resolution,
            device=device,
        )
        if not is_untrained:
            raw_ckpt = agent.load_checkpoint(ckpt_path, actor_only=True, strict_variant=True)
    else:
        raise ValueError(f"Unsupported RL method {method!r}")

    if raw_ckpt:
        extra = raw_ckpt.get("extra_metadata", {}) or {}
        ts = extra.get("train_state") if isinstance(extra.get("train_state"), dict) else {}
        ckpt_meta["train_episodes"] = extra.get("episode", ts.get("episode"))
        ckpt_meta["train_env_steps"] = extra.get("total_env_steps", ts.get("total_env_steps"))
        # Read accompanying training manifest if present alongside checkpoint
        if ckpt_path:
            ckpt_dir_parent = os.path.dirname(ckpt_path)
            run_tag = os.path.basename(ckpt_dir_parent)
            log_manifest = os.path.join(os.path.dirname(os.path.dirname(ckpt_dir_parent)), "logs", f"{run_tag}_manifest.json")
            if os.path.exists(log_manifest):
                try:
                    with open(log_manifest, "r", encoding="utf-8") as mf:
                        mdata = json.load(mf)
                    ckpt_meta["train_seed"] = (mdata.get("args") or {}).get("seed")
                    if ckpt_meta["train_env_steps"] is None:
                        ckpt_meta["train_env_steps"] = mdata.get("total_env_steps")
                    if ckpt_meta["train_episodes"] is None:
                        ckpt_meta["train_episodes"] = mdata.get("completed_episodes")
                except Exception:
                    pass
    return agent, ("untrained" if is_untrained else "trained"), ckpt_meta


def _build_env_for_method(method: str, args: argparse.Namespace) -> Tuple[MasterConfig, MultiUAVEnv]:
    cfg = get_preset_config(args.preset, num_uavs=args.num_uavs)
    cfg.perception.allow_single_uav_diagnostic = bool(args.allow_single_uav_diagnostic)
    cfg.mappo.episode_length = int(args.episode_length)
    cfg.mappo.hidden_dim = int(args.hidden_dim)
    cfg.mappo.critic_hidden_dim = int(args.critic_hidden_dim)
    cfg.planner.region_size = float(args.region_size)
    cfg.planner.voxel_resolution = float(args.voxel_res)
    cfg.perception.sensing_radius = float(args.sensing_radius)
    cfg.perception.residual_weight = float(args.residual_weight)
    cfg.perception.residual_max_ratio = float(args.residual_max_ratio)

    if method in ("astar_mappo", "hpa_mappo"):
        ptype = "hpa" if method == "hpa_mappo" else "astar"
        res_w = 0.0 if args.residual_mode == "zero" else float(args.residual_weight)
        env = AStarGuidedEnv(cfg=cfg, planner_type=ptype, residual_weight=res_w)
    else:
        env = MultiUAVEnv(cfg=cfg, has_path_context=False)
    return cfg, env


def _serialize_obstacles(obstacles: List[Any]) -> List[Any]:
    out = []
    for o in obstacles:
        if isinstance(o, dict):
            out.append(dict(o))
        else:
            out.append([float(x) for x in o])
    return out


def generate_scenario_manifest(args: argparse.Namespace) -> List[Dict[str, Any]]:
    """Builds or loads a reproducible, verified diverse multi-UAV evaluation manifest."""
    if getattr(args, "scenario_manifest", None) and os.path.exists(str(args.scenario_manifest)):
        with open(args.scenario_manifest, "r", encoding="utf-8") as mf:
            data = json.load(mf)
        return list(data["episodes"] if isinstance(data, dict) else data)

    cfg = get_preset_config(args.preset, num_uavs=args.num_uavs)
    cfg.perception.allow_single_uav_diagnostic = bool(args.allow_single_uav_diagnostic)
    cfg.mappo.episode_length = int(args.episode_length)
    probe = MultiUAVEnv(cfg=cfg, has_path_context=False, lightweight_telemetry=True, build_state=False)

    req_mode = str(args.scenario_mode).lower().strip()
    n_eps = int(args.num_episodes)
    is_empty = (str(args.preset).lower().strip() == "empty")

    if req_mode in ("diverse", "suite") or (req_mode == "default" and n_eps > 1 and not getattr(args, "fixed_ring_only", False)):
        if is_empty:
            cycle = ["obstacle_free", "crossing", "opposing", "bottleneck", "randomized", "nav_general"]
        elif cfg.physics.num_uavs == 4:
            cycle = ["default", "randomized", "crossing", "opposing", "bottleneck", "nav_general"]
        else:
            cycle = ["default", "randomized", "nav_general"]
        ep_modes = [cycle[i % len(cycle)] for i in range(n_eps)]
    elif req_mode == "cooperative":
        ep_modes = [(["crossing", "opposing", "bottleneck", "corridor"][i % 4]) for i in range(n_eps)]
    else:
        ep_modes = [req_mode for _ in range(n_eps)]

    seen_signatures = set()
    episodes: List[Dict[str, Any]] = []
    for i in range(n_eps):
        ep_seed_base = int(args.base_seed) + i * 7
        mode_i = ep_modes[i]
        chosen_spec: Optional[Dict[str, Any]] = None
        # Ensure distinct, feasible missions even when scenario_mode alone would repeat
        for attempt in range(12):
            use_mode = mode_i
            if attempt > 0 and n_eps > 1 and use_mode in ("default", "single_obstacle"):
                use_mode = "randomized" if attempt >= 1 else use_mode
            trial_seed = ep_seed_base + attempt * 37
            probe.reset(seed=trial_seed, scenario_mode=use_mode)
            starts_l = [[round(float(v), 4) for v in probe.positions[j]] for j in range(probe.num_uavs)]
            goals_l = [[round(float(v), 4) for v in probe.stations[j]] for j in range(probe.num_uavs)]
            sig = (tuple(tuple(s) for s in starts_l), tuple(tuple(g) for g in goals_l), len(probe.active_obstacles))
            if sig in seen_signatures and attempt < 11:
                continue
            ok, reason, req_t = probe.validate_scenario_feasibility(grid_res=args.voxel_res)
            chosen_spec = {
                "episode_idx": i,
                "seed": trial_seed,
                "preset": args.preset,
                "scenario_mode": use_mode,
                "bounds": list(probe.bounds),
                "obstacles": _serialize_obstacles(probe.active_obstacles),
                "starts": starts_l,
                "goals": goals_l,
                "reach_tolerance": float(cfg.physics.reach_tolerance),
                "obstacle_margin": float(cfg.physics.obstacle_margin),
                "d_safe": float(cfg.physics.d_safe),
                "v_max": float(cfg.physics.v_max),
                "a_max": float(cfg.physics.a_max),
                "delta_t": float(cfg.physics.delta_t),
                "episode_length": int(cfg.mappo.episode_length),
                "feasibility_verified": bool(ok),
                "feasibility_note": reason,
                "min_required_time_s": round(float(req_t), 2),
                "mission_budget_s": round(float(cfg.mappo.episode_length * cfg.physics.delta_t), 2),
            }
            if ok or attempt == 11:
                seen_signatures.add(sig)
                break
        episodes.append(chosen_spec)  # type: ignore[arg-type]
    return episodes


def run_benchmark(args: argparse.Namespace) -> Tuple[str, str, str]:
    t_bench0 = time.perf_counter()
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
    scenario_episodes = generate_scenario_manifest(args)
    manifest_scenarios_json = os.path.join(bench_dir, "scenario_manifest.json")
    with open(manifest_scenarios_json, "w", encoding="utf-8") as smf:
        json.dump({"schema_version": "nav_only_v1", "episodes": scenario_episodes}, smf, indent=2)

    test_seeds = [int(ep["seed"]) for ep in scenario_episodes]
    prov = _git_provenance()
    ep_rows: List[Dict[str, Any]] = []
    traj_rows: List[Dict[str, Any]] = []
    traj_meta_records: Dict[str, Any] = {}
    method_provenance: Dict[str, Dict[str, Any]] = {}
    last_cfg: Optional[MasterConfig] = None

    for method in args.methods:
        cfg, env = _build_env_for_method(method, args)
        last_cfg = cfg

        if method == "astar":
            agent_or_base = AStarBaseline(env, grid_res=args.voxel_res, planner_type="astar")
            mode_tag = "classical"
            ckpt_meta = {"checkpoint_path": None, "checkpoint_sha256": None, "train_seed": None, "train_env_steps": None, "train_episodes": None}
        elif method == "hpa":
            agent_or_base = HPABaseline(env, grid_res=args.voxel_res, region_size=args.region_size)
            mode_tag = "classical"
            ckpt_meta = {"checkpoint_path": None, "checkpoint_sha256": None, "train_seed": None, "train_env_steps": None, "train_episodes": None}
        elif method == "astar_orca":
            agent_or_base = AStarORCABaseline(env, grid_res=args.voxel_res)
            mode_tag = "classical"
            ckpt_meta = {"checkpoint_path": None, "checkpoint_sha256": None, "train_seed": None, "train_env_steps": None, "train_episodes": None}
        elif method == "rrt_star":
            agent_or_base = RRTStarBaseline(env)
            mode_tag = "classical"
            ckpt_meta = {"checkpoint_path": None, "checkpoint_sha256": None, "train_seed": None, "train_env_steps": None, "train_episodes": None}
        elif method == "sapf":
            agent_or_base = SAPFBaseline(env)
            mode_tag = "classical"
            ckpt_meta = {"checkpoint_path": None, "checkpoint_sha256": None, "train_seed": None, "train_env_steps": None, "train_episodes": None}
        else:
            agent_or_base, mode_tag, ckpt_meta = _load_or_init_agent(
                method, env, cfg, ckpt_map, args.allow_untrained_smoke, args.residual_mode, args.device
            )
        method_provenance[method] = {"mode": mode_tag, **ckpt_meta}

        suffix_map = {
            "untrained": " (Untrained)",
            "zero": " (Zero Residual)",
            "random": " (Random Residual)",
        }
        label = METHOD_DISPLAY.get(method, method) + suffix_map.get(mode_tag, "")
        print(f"[Benchmark] Evaluating {label} on preset={args.preset} mode={args.scenario_mode} ({len(scenario_episodes)} verified scenarios)...")

        for ep_idx, ep_spec in enumerate(scenario_episodes):
            ep_seed = int(ep_spec["seed"])
            ep_mode = str(ep_spec["scenario_mode"])
            noise_rng = np.random.RandomState(ep_seed + 991)
            starts_map = {j: np.asarray(ep_spec["starts"][j], dtype=np.float32) for j in range(env.num_uavs)}
            goals_map = {j: np.asarray(ep_spec["goals"][j], dtype=np.float32) for j in range(env.num_uavs)}
            obs, state = env.reset(
                seed=ep_seed,
                scenario_mode=ep_mode,
                start_positions=starts_map,
                goal_positions=goals_map,
                obstacles=ep_spec["obstacles"],
            )
            if method in ("astar", "hpa", "astar_orca", "rrt_star", "sapf"):
                agent_or_base.reset()

            if ep_idx < args.save_traj_episodes:
                meta_key = f"{method}::{ep_seed}"
                traj_meta_records[meta_key] = {
                    "method": method,
                    "preset": ep_spec["preset"],
                    "scenario_mode": ep_mode,
                    "episode_seed": ep_seed,
                    "bounds": ep_spec["bounds"],
                    "obstacles": ep_spec["obstacles"],
                    "starts": ep_spec["starts"],
                    "goals": ep_spec["goals"],
                    "reach_tolerance": ep_spec["reach_tolerance"],
                    "obstacle_margin": ep_spec["obstacle_margin"],
                    "d_safe": ep_spec["d_safe"],
                    "v_max": ep_spec["v_max"],
                    "a_max": ep_spec["a_max"],
                    "delta_t": ep_spec["delta_t"],
                }
                for j in range(env.num_uavs):
                    traj_rows.append({
                        "method": method, "preset": args.preset, "scenario_mode": ep_mode,
                        "episode_seed": ep_seed, "step": 0, "uav_id": j,
                        "x": round(float(env.positions[j][0]), 4),
                        "y": round(float(env.positions[j][1]), 4),
                        "z": round(float(env.positions[j][2]), 4),
                        "goal_x": round(float(env.stations[j][0]), 4),
                        "goal_y": round(float(env.stations[j][1]), 4),
                        "goal_z": round(float(env.stations[j][2]), 4),
                        "reach_tolerance": ep_spec["reach_tolerance"],
                        "obstacle_margin": ep_spec["obstacle_margin"],
                        "arrived": 0,
                    })

            ep_obs_cols = ep_peer_cols = 0
            ep_phys_obs_cols = ep_phys_peer_cols = 0
            ep_margin_viols = ep_prev_cols = 0
            ep_vel_viols = ep_acc_viols = ep_emerg_brake = 0
            ep_max_speed = ep_max_accel = 0.0
            ep_min_obs_c, ep_min_peer_d = float("inf"), float("inf")
            inf_times_ms: List[float] = []
            last_info: Dict[str, Any] = {}

            for step_idx in range(env.episode_length):
                t_inf0 = time.perf_counter()
                if method in ("astar", "hpa", "astar_orca", "rrt_star", "sapf"):
                    actions = agent_or_base.select_actions(obs)
                elif mode_tag == "zero":
                    actions = {j: np.zeros(3, dtype=np.float32) for j in range(env.num_uavs)}
                elif mode_tag == "random":
                    actions = {j: noise_rng.uniform(-1.0, 1.0, size=3).astype(np.float32) for j in range(env.num_uavs)}
                elif method == "cppo":
                    actions, _, _ = agent_or_base.select_actions(state, deterministic=True)
                elif method == "maddpg":
                    actions = agent_or_base.select_actions(obs, deterministic=True)
                else:
                    actions, _ = agent_or_base.select_actions(obs, deterministic=True)
                inf_times_ms.append((time.perf_counter() - t_inf0) * 1000.0)

                obs, state, _, done, last_info = env.step(actions)
                ep_obs_cols += int(last_info.get("actual_obstacle_collisions", 0))
                ep_peer_cols += int(last_info.get("actual_peer_collisions", 0))
                ep_phys_obs_cols += int(last_info.get("physical_obstacle_collisions", 0))
                ep_phys_peer_cols += int(last_info.get("physical_peer_collisions", 0))
                ep_margin_viols += int(last_info.get("safety_margin_violations", 0))
                ep_prev_cols += int(last_info.get("prevented_collisions", 0))
                ep_vel_viols += int(last_info.get("velocity_limit_violations", 0))
                ep_acc_viols += int(last_info.get("acceleration_limit_violations", 0))
                ep_emerg_brake += int(last_info.get("emergency_braking_events", 0))
                ep_max_speed = max(ep_max_speed, float(last_info.get("max_executed_speed", 0.0)))
                ep_max_accel = max(ep_max_accel, float(last_info.get("max_executed_accel", 0.0)))
                ep_min_obs_c = min(ep_min_obs_c, float(last_info.get("min_obstacle_clearance", 50.0)))
                ep_min_peer_d = min(ep_min_peer_d, float(last_info.get("min_inter_uav_separation", 100.0)))

                if ep_idx < args.save_traj_episodes:
                    for j in range(env.num_uavs):
                        traj_rows.append({
                            "method": method, "preset": args.preset, "scenario_mode": ep_mode,
                            "episode_seed": ep_seed, "step": step_idx + 1, "uav_id": j,
                            "x": round(float(env.positions[j][0]), 4),
                            "y": round(float(env.positions[j][1]), 4),
                            "z": round(float(env.positions[j][2]), 4),
                            "goal_x": round(float(env.stations[j][0]), 4),
                            "goal_y": round(float(env.stations[j][1]), 4),
                            "goal_z": round(float(env.stations[j][2]), 4),
                            "reach_tolerance": ep_spec["reach_tolerance"],
                            "obstacle_margin": ep_spec["obstacle_margin"],
                            "arrived": 1 if env.arrived_flags[j] else 0,
                        })
                if done:
                    break
            if ep_min_obs_c == float("inf"):
                ep_min_obs_c = 50.0
            if ep_min_peer_d == float("inf"):
                ep_min_peer_d = 100.0

            # Extract planner timing & cache memory cleanly
            cold_ms = query_ms = replan_ms = total_plan_ms = mem_kb = cache_hit_pct = 0.0
            planned_len = 0.0
            abs_exp = fine_exp = replan_cnt = 0
            fb_rate = 0.0
            if isinstance(env, AStarGuidedEnv):
                cold_ms = float(getattr(env, "cold_start_prep_ms", 0.0))
                query_ms = float(sum(env.cached_query_times_ms.values()))
                replan_ms = float(sum(env.replanning_times_ms.values()))
                total_plan_ms = float(sum(env.planning_times_ms.values()))
                mem_kb = float(getattr(env, "graph_memory_bytes", 0)) / 1024.0
                cache_hit_pct = 100.0 if getattr(env, "static_cache_hit", False) else 0.0
                planned_len = float(sum(env.planned_path_lengths.values()))
                abs_exp = int(sum(env.abstract_expansions.values()))
                fine_exp = int(sum(env.fine_expansions.values()))
                replan_cnt = int(sum(env.replanning_counts.values()))
                fb_rate = 100.0 if any(env.planning_fallbacks.values()) else 0.0
            elif method in ("astar", "hpa", "astar_orca"):
                cold_ms = float(getattr(agent_or_base, "cold_start_prep_ms", 0.0))
                query_ms = float(sum(agent_or_base.cached_query_times_ms.values()))
                replan_ms = float(sum(agent_or_base.replanning_times_ms.values()))
                total_plan_ms = float(sum(agent_or_base.planning_times_ms.values()))
                mem_kb = float(getattr(agent_or_base, "graph_memory_bytes", 0)) / 1024.0
                cache_hit_pct = 100.0 if getattr(agent_or_base, "static_cache_hit", False) else 0.0
                planned_len = float(sum(agent_or_base.planned_path_lengths.values()))
                abs_exp = int(sum(agent_or_base.abstract_expansions.values()))
                fine_exp = int(sum(agent_or_base.fine_expansions.values()))
                replan_cnt = int(sum(agent_or_base.replanning_counts.values()))
                fb_rate = 100.0 if any(agent_or_base.planning_fallbacks.values()) else 0.0
            elif method == "rrt_star":
                total_plan_ms = float(sum(agent_or_base.planning_times.values()))
                query_ms = total_plan_ms
                planned_len = float(sum(
                    sum(np.linalg.norm(b - a) for a, b in zip(p, p[1:]))
                    for p in agent_or_base.cached_paths.values() if p and len(p) >= 2
                ))
                fine_exp = int(sum(agent_or_base.node_expansions.values()))
                replan_cnt = int(sum(agent_or_base.replanning_counts.values()))
                fb_rate = 100.0 if any(getattr(agent_or_base, "planning_fallbacks", {}).values()) else 0.0

            cache_src = "none"
            if isinstance(env, AStarGuidedEnv) and hasattr(env, "planner"):
                cache_src = str(getattr(env.planner, "cache_source", "ram" if env.static_cache_hit else "none"))
            elif method in ("astar", "hpa", "astar_orca") and getattr(agent_or_base, "planner", None) is not None:
                cache_src = str(getattr(agent_or_base.planner, "cache_source", "ram" if agent_or_base.static_cache_hit else "none"))

            exec_len = float(sum(env.total_path_length.values()))
            straight_len = float(sum(np.linalg.norm(env.stations[j] - env.start_positions[j]) for j in range(env.num_uavs)))
            path_ratio = (exec_len / planned_len) if planned_len > 1e-4 else float("nan")
            detour_ratio = exec_len / max(1e-4, straight_len)

            fleet_arrived = bool(last_info.get("fleet_arrived", False))
            clean_succ = bool(last_info.get("collision_free_fleet_success", False))
            phys_clean_succ = bool(last_info.get("physical_collision_free_fleet_success", False))
            spl = (straight_len / max(exec_len, straight_len)) if clean_succ else 0.0

            arr_steps = [s for s in env.first_arrival_steps.values() if s is not None]
            mean_arr_t = float(np.mean(arr_steps)) * cfg.physics.delta_t if arr_steps else float("nan")
            mean_smooth = float(np.mean(list(env.cumulative_jerk_sum.values()))) / max(1, env.current_step)
            fleet_energy_j = float(sum(env.cumulative_prop_energy.values()))
            energy_goal_j = float(sum(env.energy_to_goal.values()))

            actual_cols = ep_obs_cols + ep_peer_cols
            phys_cols = ep_phys_obs_cols + ep_phys_peer_cols
            con_viols = ep_vel_viols + ep_acc_viols

            ep_rows.append({
                "method": method,
                "label": label,
                "preset": args.preset,
                "scenario_mode": ep_mode,
                "episode_seed": ep_seed,
                "cache_source": cache_src,
                "checkpoint_sha256": ckpt_meta.get("checkpoint_sha256") or "",
                "train_seed": ckpt_meta.get("train_seed") if ckpt_meta.get("train_seed") is not None else "",
                "train_env_steps": ckpt_meta.get("train_env_steps") if ckpt_meta.get("train_env_steps") is not None else "",
                "git_commit": prov.get("git_commit") or "",
                "fleet_success_pct": 100.0 if clean_succ else 0.0,
                "collision_free_fleet_success_pct": 100.0 if clean_succ else 0.0,
                "fleet_arrived_pct": 100.0 if fleet_arrived else 0.0,
                "physical_collision_free_success_pct": 100.0 if phys_clean_succ else 0.0,
                "individual_arrival_pct": round(float(last_info.get("final_arrival_rate", 0.0)), 2),
                "spl": round(spl, 4),
                "mean_arrival_time_s": round(mean_arr_t, 3) if not math.isnan(mean_arr_t) else "",
                "collision_rate_pct": 100.0 if actual_cols > 0 else 0.0,
                "physical_collision_rate_pct": 100.0 if phys_cols > 0 else 0.0,
                "safety_margin_violation_rate_pct": 100.0 if ep_margin_viols > 0 else 0.0,
                "constraint_violation_rate_pct": 100.0 if con_viols > 0 else 0.0,
                "actual_obstacle_collisions": ep_obs_cols,
                "actual_peer_collisions": ep_peer_cols,
                "actual_collisions": actual_cols,
                "physical_obstacle_collisions": ep_phys_obs_cols,
                "physical_peer_collisions": ep_phys_peer_cols,
                "physical_collisions": phys_cols,
                "safety_margin_violations": ep_margin_viols,
                "proposed_collisions": int(env.episode_proposed_collisions),
                "prevented_collisions": ep_prev_cols,
                "velocity_limit_violations": ep_vel_viols,
                "acceleration_limit_violations": ep_acc_viols,
                "emergency_braking_events": ep_emerg_brake,
                "max_executed_speed_mps": round(ep_max_speed, 3),
                "max_executed_accel_mps2": round(ep_max_accel, 3),
                "safety_interventions": int(env.episode_interventions),
                "min_obstacle_clearance_m": round(ep_min_obs_c, 3),
                "min_inter_uav_separation_m": round(ep_min_peer_d, 3),
                "planned_path_length_m": round(planned_len, 2),
                "executed_path_length_m": round(exec_len, 2),
                "succ_only_executed_path_length_m": round(exec_len, 2) if clean_succ else "",
                "path_length_ratio": round(path_ratio, 4) if not math.isnan(path_ratio) else "",
                "detour_ratio": round(detour_ratio, 4),
                "succ_only_detour_ratio": round(detour_ratio, 4) if clean_succ else "",
                "fleet_propulsion_energy_j": round(fleet_energy_j, 2),
                "succ_only_fleet_propulsion_energy_j": round(fleet_energy_j, 2) if clean_succ else "",
                "energy_to_goal_j": round(energy_goal_j, 2),
                "trajectory_smoothness": round(mean_smooth, 4),
                "cold_start_prep_ms": round(cold_ms, 3),
                "cached_query_time_ms": round(query_ms, 3),
                "replanning_latency_ms": round(replan_ms, 3),
                "global_planning_time_ms": round(total_plan_ms, 3),
                "total_planning_with_prep_ms": round(cold_ms + total_plan_ms, 3),
                "graph_memory_kb": round(mem_kb, 2),
                "static_cache_hit_pct": round(cache_hit_pct, 1),
                "local_inference_time_ms": round(float(np.mean(inf_times_ms)) if inf_times_ms else 0.0, 4),
                "abstract_expansions": abs_exp,
                "fine_expansions": fine_exp,
                "replanning_count": replan_cnt,
                "fallback_pct": fb_rate,
                "steps": int(env.current_step),
                "env_interactions": int(env.current_step) * int(env.num_uavs),
            })

    ep_csv = os.path.join(bench_dir, "benchmark_episodes.csv")
    sum_csv = os.path.join(bench_dir, "benchmark_summary.csv")
    traj_csv = os.path.join(bench_dir, "benchmark_trajectories.csv")
    traj_meta_json = os.path.join(bench_dir, "benchmark_trajectories_meta.json")
    manifest_json = os.path.join(bench_dir, "benchmark_manifest.json")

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
        with open(traj_meta_json, "w", encoding="utf-8") as tf:
            json.dump({"schema_version": "nav_only_v1", "episodes": traj_meta_records}, tf, indent=2)

    metric_keys = [
        "fleet_success_pct", "collision_free_fleet_success_pct", "fleet_arrived_pct",
        "physical_collision_free_success_pct", "individual_arrival_pct", "spl",
        "mean_arrival_time_s", "collision_rate_pct", "physical_collision_rate_pct",
        "safety_margin_violation_rate_pct", "constraint_violation_rate_pct",
        "actual_obstacle_collisions", "actual_peer_collisions", "actual_collisions",
        "physical_collisions", "safety_margin_violations", "proposed_collisions", "prevented_collisions",
        "velocity_limit_violations", "acceleration_limit_violations", "emergency_braking_events",
        "max_executed_speed_mps", "max_executed_accel_mps2", "safety_interventions",
        "min_obstacle_clearance_m", "min_inter_uav_separation_m",
        "planned_path_length_m", "executed_path_length_m", "succ_only_executed_path_length_m",
        "path_length_ratio", "detour_ratio", "succ_only_detour_ratio",
        "fleet_propulsion_energy_j", "succ_only_fleet_propulsion_energy_j", "energy_to_goal_j",
        "trajectory_smoothness", "cold_start_prep_ms", "cached_query_time_ms",
        "replanning_latency_ms", "global_planning_time_ms", "total_planning_with_prep_ms",
        "graph_memory_kb", "static_cache_hit_pct", "local_inference_time_ms",
        "abstract_expansions", "fine_expansions", "replanning_count", "fallback_pct",
    ]
    summary_rows: List[Dict[str, Any]] = []
    for method in args.methods:
        sub = [r for r in ep_rows if r["method"] == method]
        if not sub:
            continue
        n_succ = sum(1 for r in sub if float(r["fleet_success_pct"]) >= 99.9)
        m_prov = method_provenance.get(method, {})
        total_eval_steps = sum(int(r["steps"]) for r in sub)
        total_eval_inter = sum(int(r["env_interactions"]) for r in sub)
        row: Dict[str, Any] = {
            "method": method,
            "label": sub[0]["label"],
            "preset": args.preset,
            "scenario_mode": args.scenario_mode,
            "n_episodes": len(sub),
            "n_successful_episodes": n_succ,
            "n_failed_episodes": len(sub) - n_succ,
            "test_base_seed": args.base_seed,
            "test_env_steps": total_eval_steps,
            "test_env_interactions": total_eval_inter,
            "checkpoint_path": m_prov.get("checkpoint_path") or "",
            "checkpoint_sha256": m_prov.get("checkpoint_sha256") or "",
            "train_seed": m_prov.get("train_seed") if m_prov.get("train_seed") is not None else "",
            "train_env_steps": m_prov.get("train_env_steps") if m_prov.get("train_env_steps") is not None else "",
            "git_commit": prov.get("git_commit") or "",
        }
        for mk in metric_keys:
            vals = [float(r[mk]) for r in sub if r[mk] != ""]
            if mk in BINOMIAL_RATE_KEYS and vals:
                k_pos = sum(1 for v in vals if v >= 50.0)
                w_low, w_high, w_hw = _wilson_ci_pct(k_pos, len(vals))
                m, s, _ = _mean_std_ci(vals)
                row[f"{mk}_mean"] = round(m, 4) if not math.isnan(m) else ""
                row[f"{mk}_std"] = round(s, 4) if not math.isnan(s) else ""
                row[f"{mk}_ci95"] = round(w_hw, 4)
                row[f"{mk}_ci95_low"] = round(w_low, 4)
                row[f"{mk}_ci95_high"] = round(w_high, 4)
            else:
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

        print("\n" + "=" * 102)
        print(f" BENCHMARK SUMMARY ({args.preset} / {args.scenario_mode}, n={args.num_episodes} seeds)")
        print("=" * 102)
        print(
            f" {'Method':<28s} | {'Clean%':>6s} | {'Arr%':>6s} | {'SPL':>5s} | {'Cols':>5s} | "
            f"{'ConV':>5s} | {'MinC(m)':>7s} | {'Query(ms)':>9s} | {'Cold(ms)':>8s}"
        )
        print("-" * 102)
        for r in summary_rows:
            conv = float(r["velocity_limit_violations_mean"] or 0.0) + float(r["acceleration_limit_violations_mean"] or 0.0)
            print(
                f" {r['label']:<28.28s} | {r['collision_free_fleet_success_pct_mean']:6.1f} | "
                f"{r['fleet_arrived_pct_mean']:6.1f} | {r['spl_mean']:5.3f} | {r['actual_collisions_mean']:5.2f} | "
                f"{conv:5.2f} | {r['min_obstacle_clearance_m_mean']:7.2f} | "
                f"{r['cached_query_time_ms_mean']:9.2f} | {r['cold_start_prep_ms_mean']:8.2f}"
            )
        print("=" * 102)

    manifest = {
        "schema_version": "nav_only_v1",
        **prov,
        "args": vars(args),
        "config": asdict(last_cfg) if last_cfg is not None else None,
        "test_seeds": test_seeds,
        "scenario_manifest_json": manifest_scenarios_json,
        "method_provenance": method_provenance,
        "checkpoint_hashes": {k: _file_sha256(v) for k, v in ckpt_map.items() if v},
        "elapsed_s": round(time.perf_counter() - t_bench0, 3),
        "episode_csv": ep_csv,
        "summary_csv": sum_csv,
        "trajectory_csv": traj_csv,
        "trajectory_meta_json": traj_meta_json if traj_rows else None,
    }
    with open(manifest_json, "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)

    return ep_csv, sum_csv, traj_csv


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fair Navigation-Only Multi-UAV Benchmark Evaluator")
    p.add_argument("--methods", nargs="+", choices=ALL_BENCHMARK_METHODS, default=PRIMARY_BENCHMARK_METHODS)
    p.add_argument("--preset", choices=list(ENV_PRESETS.keys()), default="benchmark")
    p.add_argument("--scenario_mode", type=str, default="diverse")
    p.add_argument("--scenario_manifest", type=str, default=None, help="Optional pre-generated scenario_manifest.json path")
    p.add_argument("--fixed_ring_only", action="store_true", help="Explicitly repeat canonical fixed ring when scenario_mode=default")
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
    p.add_argument("--residual_mode", choices=["trained", "zero", "random", "untrained"], default="trained")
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
