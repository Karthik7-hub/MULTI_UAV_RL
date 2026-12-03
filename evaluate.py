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
from utils.device import DeviceManager, set_global_seeds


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


def _parse_ckpt_list(raw: Any) -> List[str]:
    if not raw:
        return []
    items = raw if isinstance(raw, (list, tuple)) else [raw]
    out: List[str] = []
    for item in items:
        for part in str(item).split(","):
            s = part.strip()
            if s:
                out.append(s)
    return out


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
    "strict_fleet_success_pct",
    "fleet_arrived_pct",
    "physical_collision_free_success_pct",
    "collision_rate_pct",
    "physical_collision_rate_pct",
    "safety_margin_violation_rate_pct",
    "constraint_violation_rate_pct",
}

_STUDENT_T_975_TABLE = {
    1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706,
    6: 2.4469, 7: 2.3646, 8: 2.3060, 9: 2.2622, 10: 2.2281,
    11: 2.2010, 12: 2.1788, 13: 2.1604, 14: 2.1448, 15: 2.1314,
    16: 2.1199, 17: 2.1098, 18: 2.1009, 19: 2.0930, 20: 2.0860,
    25: 2.0595, 30: 2.0423,
}


def _t_crit_975(df: int) -> float:
    if df <= 0:
        return 1.96
    if df in _STUDENT_T_975_TABLE:
        return _STUDENT_T_975_TABLE[df]
    if df > 30:
        return 1.96
    for k in sorted(_STUDENT_T_975_TABLE.keys()):
        if k >= df:
            return _STUDENT_T_975_TABLE[k]
    return 1.96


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


def _cluster_seed_stats(cluster_means: List[float]) -> Tuple[float, float, float]:
    clean = [float(v) for v in cluster_means if v is not None and not math.isnan(float(v))]
    if not clean:
        return float("nan"), float("nan"), float("nan")
    arr = np.asarray(clean, dtype=np.float64)
    m = float(arr.mean())
    if len(arr) < 2:
        return m, float("nan"), float("nan")
    s = float(arr.std(ddof=1))
    ci = _t_crit_975(len(arr) - 1) * s / math.sqrt(len(arr))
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
        return residual_mode, residual_mode, {"checkpoint_path": None, "checkpoint_sha256": None, "train_seed": None, "train_env_steps": None, "train_episodes": None}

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

    ckpt_peek: Dict[str, Any] = {}
    if not is_untrained and ckpt_path:
        ckpt_peek = DeviceManager.safe_load_checkpoint(ckpt_path, DeviceManager.select_device(device))
    h_dim = int(ckpt_peek.get("hidden_dim", cfg.mappo.hidden_dim)) if isinstance(ckpt_peek, dict) else int(cfg.mappo.hidden_dim)
    ch_dim = int(ckpt_peek.get("critic_hidden_dim", cfg.mappo.critic_hidden_dim)) if isinstance(ckpt_peek, dict) else int(cfg.mappo.critic_hidden_dim)
    ckpt_bounded_gauss = bool(ckpt_peek.get("bounded_gaussian", False)) if isinstance(ckpt_peek, dict) else False
    ckpt_layer_norm = bool(ckpt_peek.get("use_layer_norm", False)) if isinstance(ckpt_peek, dict) else False

    if method == "mappo_pure":
        agent = MAPPOAgent(
            obs_dim=env.obs_dim, state_dim=env.state_dim, num_uavs=env.num_uavs,
            hidden_dim=h_dim, critic_hidden_dim=ch_dim,
            v_max=cfg.physics.v_max, delta_t=cfg.physics.delta_t,
            d_safe=cfg.physics.d_safe, reach_tolerance=cfg.physics.reach_tolerance,
            sensing_radius=cfg.perception.sensing_radius,
            policy_variant="pure", action_scale=1.0, has_path_context=False,
            planner_type="none", region_size=cfg.planner.region_size,
            voxel_resolution=cfg.planner.voxel_resolution,
            bounded_gaussian=ckpt_bounded_gauss, use_layer_norm=ckpt_layer_norm,
            device=device,
        )
        if not is_untrained:
            raw_ckpt = agent.load_checkpoint(ckpt_path, actor_only=True, strict_variant=True)
    elif method == "ippo":
        agent = IPPOAgent(
            obs_dim=env.obs_dim, num_uavs=env.num_uavs,
            hidden_dim=h_dim, critic_hidden_dim=ch_dim,
            v_max=cfg.physics.v_max, delta_t=cfg.physics.delta_t,
            d_safe=cfg.physics.d_safe, reach_tolerance=cfg.physics.reach_tolerance,
            sensing_radius=cfg.perception.sensing_radius, device=device,
        )
        if not is_untrained:
            raw_ckpt = agent.load_checkpoint(ckpt_path, actor_only=True)
    elif method == "maddpg":
        agent = MADDPGAgent(
            obs_dim=env.obs_dim, state_dim=env.state_dim, num_uavs=env.num_uavs,
            hidden_dim=h_dim, critic_hidden_dim=ch_dim,
            v_max=cfg.physics.v_max, delta_t=cfg.physics.delta_t,
            d_safe=cfg.physics.d_safe, reach_tolerance=cfg.physics.reach_tolerance,
            sensing_radius=cfg.perception.sensing_radius, device=device,
        )
        if not is_untrained:
            raw_ckpt = agent.load_checkpoint(ckpt_path, actor_only=True)
    elif method == "cppo":
        agent = CPPOAgent(
            state_dim=env.state_dim, num_uavs=env.num_uavs,
            hidden_dim=h_dim, critic_hidden_dim=ch_dim,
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
            hidden_dim=h_dim, critic_hidden_dim=ch_dim,
            v_max=cfg.physics.v_max, delta_t=cfg.physics.delta_t,
            d_safe=cfg.physics.d_safe, reach_tolerance=cfg.physics.reach_tolerance,
            sensing_radius=cfg.perception.sensing_radius,
            policy_variant=variant, action_scale=cfg.perception.residual_max_ratio,
            has_path_context=True, planner_type=ptype,
            region_size=cfg.planner.region_size, voxel_resolution=cfg.planner.voxel_resolution,
            bounded_gaussian=ckpt_bounded_gauss, use_layer_norm=ckpt_layer_norm,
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
        if extra.get("train_seed", ts.get("train_seed")) is not None:
            ckpt_meta["train_seed"] = extra.get("train_seed", ts.get("train_seed"))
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
    if getattr(args, "disable_safety_filter", False):
        cfg.physics.enable_safety_filter = False

    if method in ("astar_mappo", "hpa_mappo"):
        ptype = "hpa" if method == "hpa_mappo" else "astar"
        res_w = 0.0 if args.residual_mode == "zero" else float(args.residual_weight)
        env = AStarGuidedEnv(
            cfg=cfg,
            planner_type=ptype,
            residual_weight=res_w,
            build_state=(method == "cppo"),
            defer_initial_plan=True,
        )
    else:
        env = MultiUAVEnv(cfg=cfg, has_path_context=False, build_state=(method == "cppo"))
    return cfg, env


def _serialize_obstacles(obstacles: List[Any]) -> List[Any]:
    out = []
    for o in obstacles:
        if isinstance(o, dict):
            out.append(dict(o))
        else:
            out.append([float(x) for x in o])
    return out


def _sync_cuda_if_needed(device: Any) -> None:
    try:
        import torch

        dev_str = str(device)
        if "cuda" in dev_str and torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def _fmt_num_or_na(val: Any, width: int, fmt: str) -> str:
    if val in ("", None):
        return f"{'N/A':>{width}s}"
    return f"{float(val):{width}{fmt}}"


def _compute_nominal_feasible_length_m(probe: MultiUAVEnv) -> float:
    nom_paths = getattr(probe, "_last_nominal_paths", None)
    if isinstance(nom_paths, dict) and len(nom_paths) == probe.num_uavs:
        tot = 0.0
        for j in range(probe.num_uavs):
            pts = nom_paths.get(j) or []
            if len(pts) >= 2:
                tot += float(sum(np.linalg.norm(np.asarray(b) - np.asarray(a)) for a, b in zip(pts, pts[1:])))
            else:
                tot += float(np.linalg.norm(probe.stations[j] - probe.positions[j]))
        return tot
    return float(sum(np.linalg.norm(probe.stations[j] - probe.positions[j]) for j in range(probe.num_uavs)))


def _prewarm_planner_caches(
    scenario_episodes: List[Dict[str, Any]],
    args: argparse.Namespace,
    cfg: MasterConfig,
    ptype: str,
) -> None:
    from models.astar import AStar3DPlanner
    from models.hpa import HierarchicalAStar

    seen_maps = set()
    for ep in scenario_episodes:
        bnds = tuple(float(v) for v in ep["bounds"])
        obs = list(ep["obstacles"])
        map_key = (ptype, bnds, round(float(args.voxel_res), 6), round(float(args.region_size), 6), len(obs))
        if map_key in seen_maps:
            continue
        seen_maps.add(map_key)
        if ptype == "hpa":
            HierarchicalAStar(
                obstacles=obs,
                bounds=bnds,
                grid_res=float(args.voxel_res),
                region_size=float(args.region_size),
                d_safe=float(cfg.physics.d_safe),
                obstacle_margin=float(cfg.physics.obstacle_margin),
                max_abstract_expansions=cfg.planner.max_abstract_expansions,
                max_fine_expansions=cfg.planner.max_fine_expansions,
            )
        else:
            AStar3DPlanner(
                obstacles=obs,
                bounds=bnds,
                grid_res=float(args.voxel_res),
                d_safe=float(cfg.physics.d_safe),
                obstacle_margin=float(cfg.physics.obstacle_margin),
            )


def generate_scenario_manifest(args: argparse.Namespace) -> List[Dict[str, Any]]:
    """Builds or loads and validates a reproducible, strictly verified multi-UAV evaluation manifest."""
    cfg = get_preset_config(args.preset, num_uavs=args.num_uavs)
    cfg.perception.allow_single_uav_diagnostic = bool(args.allow_single_uav_diagnostic)
    cfg.mappo.episode_length = int(args.episode_length)
    probe = MultiUAVEnv(cfg=cfg, has_path_context=False, lightweight_telemetry=True, build_state=False)
    allow_infeasible = bool(getattr(args, "allow_infeasible_episodes", False))

    if getattr(args, "scenario_manifest", None) and os.path.exists(str(args.scenario_manifest)):
        with open(args.scenario_manifest, "r", encoding="utf-8") as mf:
            data = json.load(mf)
        loaded_eps = list(data["episodes"] if isinstance(data, dict) else data)
        if not loaded_eps:
            raise ValueError(f"Loaded scenario manifest '{args.scenario_manifest}' contains no episodes.")
        validated: List[Dict[str, Any]] = []
        for idx_l, raw_ep in enumerate(loaded_eps):
            ep = dict(raw_ep)
            ep_starts = ep.get("starts") or []
            ep_goals = ep.get("goals") or []
            if len(ep_starts) != int(args.num_uavs) or len(ep_goals) != int(args.num_uavs):
                raise ValueError(
                    f"Loaded manifest episode {idx_l} has num_uavs={len(ep_starts)}/{len(ep_goals)}, expected {args.num_uavs}."
                )
            cfg_checks = [
                ("d_safe", float(cfg.physics.d_safe)),
                ("obstacle_margin", float(cfg.physics.obstacle_margin)),
                ("v_max", float(cfg.physics.v_max)),
                ("a_max", float(cfg.physics.a_max)),
                ("delta_t", float(cfg.physics.delta_t)),
            ]
            for fld, exp_val in cfg_checks:
                if fld in ep and abs(float(ep[fld]) - exp_val) > 1e-4:
                    raise ValueError(
                        f"Loaded manifest episode {idx_l} parameter mismatch for {fld}: manifest={ep[fld]} vs eval={exp_val}."
                    )
            if "episode_length" in ep and int(ep["episode_length"]) != int(cfg.mappo.episode_length):
                raise ValueError(
                    f"Loaded manifest episode {idx_l} episode_length={ep['episode_length']} mismatches eval={cfg.mappo.episode_length}."
                )
            if "bounds" in ep and len(ep["bounds"]) == 6:
                if any(abs(float(a) - float(b)) > 1e-3 for a, b in zip(ep["bounds"], probe.bounds)):
                    raise ValueError(
                        f"Loaded manifest episode {idx_l} bounds={ep['bounds']} mismatches preset bounds={list(probe.bounds)}."
                    )
            starts_map = {j: np.asarray(ep_starts[j], dtype=np.float32) for j in range(args.num_uavs)}
            goals_map = {j: np.asarray(ep_goals[j], dtype=np.float32) for j in range(args.num_uavs)}
            probe.reset(
                seed=int(ep.get("seed", int(args.base_seed) + idx_l)),
                scenario_mode=str(ep.get("scenario_mode", args.scenario_mode)),
                start_positions=starts_map,
                goal_positions=goals_map,
                obstacles=list(ep.get("obstacles", [])),
            )
            ok, reason, req_t = probe.validate_scenario_feasibility(grid_res=args.voxel_res)
            if not ok and not allow_infeasible:
                raise ValueError(
                    f"Loaded manifest episode {idx_l} (seed={ep.get('seed')}, mode={ep.get('scenario_mode')}) "
                    f"failed feasibility verification under evaluation config: {reason}"
                )
            ep["feasibility_verified"] = bool(ok)
            ep["feasibility_note"] = reason
            ep["min_required_time_s"] = round(float(req_t), 2)
            ep["mission_budget_s"] = round(float(cfg.mappo.episode_length * cfg.physics.delta_t), 2)
            ep.setdefault("nominal_feasible_path_length_m", round(_compute_nominal_feasible_length_m(probe), 4))
            validated.append(ep)
        return validated

    req_mode = str(args.scenario_mode).lower().strip()
    n_eps = int(args.num_episodes)
    is_empty = (str(args.preset).lower().strip() == "empty")

    if req_mode in ("diverse", "suite") or (req_mode == "default" and n_eps > 1 and not getattr(args, "fixed_ring_only", False)):
        if is_empty:
            cycle = ["obstacle_free", "crossing", "opposing", "bottleneck", "swap", "merging"]
        elif cfg.physics.num_uavs >= 2:
            cycle = [
                "crossing", "opposing", "bottleneck", "swap", "merging",
                "obstacle_constrained", "dense", "nav_general", "randomized", "default",
            ]
        else:
            cycle = ["obstacle_free", "single_obstacle", "nav_general"]
        ep_modes = [cycle[i % len(cycle)] for i in range(n_eps)]
    elif req_mode == "cooperative":
        ep_modes = [(["crossing", "opposing", "bottleneck", "swap", "merging", "corridor"][i % 6]) for i in range(n_eps)]
    else:
        ep_modes = [req_mode for _ in range(n_eps)]

    seen_signatures = set()
    episodes: List[Dict[str, Any]] = []
    for i in range(n_eps):
        ep_seed_base = int(args.base_seed) + i * 7
        mode_i = ep_modes[i]
        chosen_spec: Optional[Dict[str, Any]] = None
        last_candidate: Optional[Dict[str, Any]] = None
        rejections: List[str] = []
        max_attempts = 6 if allow_infeasible else 24
        for attempt in range(max_attempts):
            use_mode = mode_i
            if not allow_infeasible and attempt >= 12 and not getattr(args, "fixed_ring_only", False) and (n_eps > 1 or req_mode in ("diverse", "suite", "cooperative")):
                use_mode = "randomized"
            elif attempt > 0 and n_eps > 1 and use_mode in ("default", "single_obstacle"):
                use_mode = "randomized"
            trial_seed = ep_seed_base + attempt * 37
            probe.reset(seed=trial_seed, scenario_mode=use_mode)
            starts_l = [[round(float(v), 4) for v in probe.positions[j]] for j in range(probe.num_uavs)]
            goals_l = [[round(float(v), 4) for v in probe.stations[j]] for j in range(probe.num_uavs)]
            sig = (tuple(tuple(s) for s in starts_l), tuple(tuple(g) for g in goals_l), len(probe.active_obstacles))
            if sig in seen_signatures and attempt < max_attempts - 1:
                rejections.append(f"attempt {attempt}: duplicate signature")
                continue
            ok, reason, req_t = probe.validate_scenario_feasibility(grid_res=args.voxel_res)
            diff_stats = probe.assess_nominal_interaction_difficulty(
                getattr(probe, "_last_nominal_paths", None),
                grid_res=max(8.0, float(args.voxel_res)),
            )
            nom_len_m = _compute_nominal_feasible_length_m(probe)
            cand_spec = {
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
                "nominal_feasible_path_length_m": round(float(nom_len_m), 4),
                "rejection_reasons_before_accept": list(rejections),
                **diff_stats,
            }
            last_candidate = cand_spec
            if ok:
                seen_signatures.add(sig)
                chosen_spec = cand_spec
                break
            rejections.append(f"attempt {attempt} (seed={trial_seed}, mode={use_mode}): {reason}")

        if chosen_spec is None:
            if allow_infeasible and last_candidate is not None:
                chosen_spec = last_candidate
            else:
                raise RuntimeError(
                    f"Failed to generate a feasible evaluation mission for slot {i} "
                    f"(preset={args.preset}, mode={mode_i}, episode_length={cfg.mappo.episode_length}) "
                    f"after {max_attempts} attempts. Rejections: {rejections[:5]}"
                )
        episodes.append(chosen_spec)
    return episodes


def run_benchmark(args: argparse.Namespace) -> Tuple[str, str, str]:
    dev_resolved = DeviceManager.select_device(args.device)
    prev_torch_threads: Optional[int] = None
    if dev_resolved.type == "cpu":
        try:
            import torch

            prev_torch_threads = int(torch.get_num_threads())
            if prev_torch_threads != 1:
                torch.set_num_threads(1)
        except Exception:
            prev_torch_threads = None
    try:
        return _run_benchmark_impl(args)
    finally:
        if prev_torch_threads is not None:
            try:
                import torch

                torch.set_num_threads(prev_torch_threads)
            except Exception:
                pass


def _run_benchmark_impl(args: argparse.Namespace) -> Tuple[str, str, str]:
    t_bench0 = time.perf_counter()
    set_global_seeds(args.base_seed)
    os.makedirs(args.output_dir, exist_ok=True)
    bench_dir = os.path.join(args.output_dir, "benchmarks")
    os.makedirs(bench_dir, exist_ok=True)

    pub_strict = bool(getattr(args, "publication_strict", False))
    eff_cache_mode = "cold" if getattr(args, "force_cold_start", False) else str(getattr(args, "cache_mode", "isolated_amortized"))
    if pub_strict:
        if getattr(args, "allow_untrained_smoke", False):
            raise ValueError("--publication_strict rejects --allow_untrained_smoke.")
        if getattr(args, "allow_infeasible_episodes", False):
            raise ValueError("--publication_strict rejects --allow_infeasible_episodes.")
        if getattr(args, "disable_safety_filter", False):
            raise ValueError("--publication_strict rejects --disable_safety_filter.")
        if any(m in ("astar_mappo", "hpa_mappo") for m in args.methods) and str(args.residual_mode) != "trained":
            raise ValueError(f"--publication_strict requires residual_mode='trained' (got {args.residual_mode!r}).")

    ckpt_map = {
        "mappo_pure": args.ckpt_mappo_pure,
        "ippo": args.ckpt_ippo,
        "maddpg": args.ckpt_maddpg,
        "cppo": args.ckpt_cppo,
        "astar_mappo": args.ckpt_astar_mappo,
        "hpa_mappo": args.ckpt_hpa_mappo,
    }
    ckpt_lists = {k: _parse_ckpt_list(v) for k, v in ckpt_map.items()}
    for k, paths_l in ckpt_lists.items():
        if len(paths_l) > 1:
            seen_h = set()
            for p_ck in paths_l:
                h_ck = _file_sha256(p_ck)
                if h_ck is None:
                    raise FileNotFoundError(f"Checkpoint '{p_ck}' for {k} not found.")
                if h_ck in seen_h:
                    raise ValueError(f"Duplicate checkpoint hash detected for {k}: {p_ck}")
                seen_h.add(h_ck)

    scenario_episodes = generate_scenario_manifest(args)
    manifest_scenarios_json = os.path.join(bench_dir, "scenario_manifest.json")
    with open(manifest_scenarios_json, "w", encoding="utf-8") as smf:
        json.dump({"schema_version": "nav_only_v1", "episodes": scenario_episodes}, smf, indent=2)
    scenario_manifest_sha = _file_sha256(manifest_scenarios_json)

    traj_episode_indices = set()
    if int(args.save_traj_episodes) > 0:
        target_cap = max(int(args.save_traj_episodes), 3) if str(args.scenario_mode).lower() in ("diverse", "cooperative") else int(args.save_traj_episodes)
        for pref_mode in ("crossing", "opposing", "bottleneck", "swap"):
            for idx_e, sp_e in enumerate(scenario_episodes):
                if str(sp_e.get("scenario_mode", "")) == pref_mode and idx_e not in traj_episode_indices:
                    traj_episode_indices.add(idx_e)
                    break
            if len(traj_episode_indices) >= target_cap:
                break
        for idx_e in range(len(scenario_episodes)):
            if len(traj_episode_indices) >= int(args.save_traj_episodes):
                break
            traj_episode_indices.add(idx_e)
        if 0 not in traj_episode_indices and len(scenario_episodes) > 0 and len(traj_episode_indices) < target_cap:
            traj_episode_indices.add(0)

    def _fleet_min_peer_dists(env_obj: MultiUAVEnv) -> Dict[int, Optional[float]]:
        out: Dict[int, Optional[float]] = {}
        ids = list(range(env_obj.num_uavs))
        for j in ids:
            pj = env_obj.positions[j]
            best = float("inf")
            for k in ids:
                if k == j or (env_obj.arrived_flags.get(j, False) and env_obj.arrived_flags.get(k, False)):
                    continue
                d = float(np.linalg.norm(pj - env_obj.positions[k]))
                if d < best:
                    best = d
            if not math.isfinite(best):
                # If all peers already arrived while UAV j is still flying, measure nearest peer directly
                for k in ids:
                    if k == j:
                        continue
                    d = float(np.linalg.norm(pj - env_obj.positions[k]))
                    if d < best:
                        best = d
            out[j] = round(best, 4) if math.isfinite(best) else None
        return out

    def _extract_reference_paths(env_obj: MultiUAVEnv, ag_obj: Any) -> Dict[str, List[List[float]]]:
        raw = None
        if isinstance(env_obj, AStarGuidedEnv) and getattr(env_obj, "global_paths", None):
            raw = env_obj.global_paths
        elif getattr(ag_obj, "global_paths", None):
            raw = ag_obj.global_paths
        elif getattr(ag_obj, "cached_paths", None):
            raw = ag_obj.cached_paths
        if not isinstance(raw, dict):
            return {}
        out: Dict[str, List[List[float]]] = {}
        for uid, pts in raw.items():
            if pts:
                out[str(uid)] = [[round(float(c), 3) for c in pt] for pt in pts]
        return out

    test_seeds = [int(ep["seed"]) for ep in scenario_episodes]
    prov = _git_provenance()
    ep_rows: List[Dict[str, Any]] = []
    traj_rows: List[Dict[str, Any]] = []
    traj_meta_records: Dict[str, Any] = {}
    method_provenance: Dict[str, Dict[str, Any]] = {}
    last_cfg: Optional[MasterConfig] = None

    for method in args.methods:
        t_method0 = time.perf_counter()
        cfg, env = _build_env_for_method(method, args)
        last_cfg = cfg
        has_global_planner = method in ("astar", "hpa", "astar_orca", "rrt_star", "astar_mappo", "hpa_mappo")
        has_static_abstraction = method in ("astar", "hpa", "astar_orca", "astar_mappo", "hpa_mappo")

        is_classical = method in ("astar", "hpa", "astar_orca", "rrt_star", "sapf")
        is_hybrid = method in ("astar_mappo", "hpa_mappo")
        if is_classical or (is_hybrid and args.residual_mode in ("zero", "random", "untrained")):
            run_ckpts: List[Optional[str]] = [None]
        elif ckpt_lists.get(method):
            run_ckpts = list(ckpt_lists[method])
        else:
            run_ckpts = [None]

        seed_metas: List[Dict[str, Any]] = []
        mode_tag = "classical"
        label = METHOD_DISPLAY.get(method, method)
        for ckpt_idx, single_ckpt in enumerate(run_ckpts):
            classical_base: Any = None
            rl_agent: Any = None
            if method == "astar":
                classical_base = AStarBaseline(env, grid_res=args.voxel_res, planner_type="astar", defer_initial_plan=True)
                mode_tag = "classical"
                ckpt_meta = {"checkpoint_path": None, "checkpoint_sha256": None, "train_seed": None, "train_env_steps": None, "train_episodes": None}
            elif method == "hpa":
                classical_base = HPABaseline(env, grid_res=args.voxel_res, region_size=args.region_size, defer_initial_plan=True)
                mode_tag = "classical"
                ckpt_meta = {"checkpoint_path": None, "checkpoint_sha256": None, "train_seed": None, "train_env_steps": None, "train_episodes": None}
            elif method == "astar_orca":
                classical_base = AStarORCABaseline(env, grid_res=args.voxel_res, defer_initial_plan=True)
                mode_tag = "classical"
                ckpt_meta = {"checkpoint_path": None, "checkpoint_sha256": None, "train_seed": None, "train_env_steps": None, "train_episodes": None}
            elif method == "rrt_star":
                classical_base = RRTStarBaseline(env)
                mode_tag = "classical"
                ckpt_meta = {"checkpoint_path": None, "checkpoint_sha256": None, "train_seed": None, "train_env_steps": None, "train_episodes": None}
            elif method == "sapf":
                classical_base = SAPFBaseline(env)
                mode_tag = "classical"
                ckpt_meta = {"checkpoint_path": None, "checkpoint_sha256": None, "train_seed": None, "train_env_steps": None, "train_episodes": None}
            else:
                rl_agent, mode_tag, ckpt_meta = _load_or_init_agent(
                    method, env, cfg, {method: single_ckpt}, args.allow_untrained_smoke, args.residual_mode, args.device
                )
            agent_or_base: Any = classical_base if is_classical else rl_agent
            if pub_strict and mode_tag == "trained":
                ep_tr = ckpt_meta.get("train_episodes")
                if ep_tr is not None and int(ep_tr) < 50:
                    raise ValueError(
                        f"--publication_strict rejected under-trained/smoke checkpoint for {method}: "
                        f"train_episodes={ep_tr} ({single_ckpt})."
                    )
                if single_ckpt and "smoke" in os.path.basename(str(single_ckpt)).lower():
                    raise ValueError(f"--publication_strict rejected smoke checkpoint path for {method}: {single_ckpt}.")
            seed_metas.append(ckpt_meta)

            # Enforce strict per-method cache isolation / paired cold vs warm cache control
            if has_static_abstraction:
                from models.astar import AStar3DPlanner
                from models.hpa import HierarchicalAStar

                HierarchicalAStar.clear_cache(clear_disk=True)
                AStar3DPlanner.clear_grid_cache()
                if eff_cache_mode == "warm":
                    warm_ptype = "hpa" if method in ("hpa", "hpa_mappo") else "astar"
                    _prewarm_planner_caches(scenario_episodes, args, cfg, warm_ptype)

            suffix_map = {
                "untrained": " (Untrained)",
                "zero": " (Zero Residual)",
                "random": " (Random Residual)",
            }
            label = METHOD_DISPLAY.get(method, method) + suffix_map.get(mode_tag, "")
            seed_note = f" [train_seed={ckpt_meta.get('train_seed')}]" if len(run_ckpts) > 1 else ""
            print(f"[Benchmark] Evaluating {label}{seed_note} (cache={eff_cache_mode}) on preset={args.preset} mode={args.scenario_mode} ({len(scenario_episodes)} verified scenarios)...")

            for ep_idx, ep_spec in enumerate(scenario_episodes):
                if eff_cache_mode == "cold" and has_static_abstraction:
                    from models.astar import AStar3DPlanner
                    from models.hpa import HierarchicalAStar

                    HierarchicalAStar.clear_cache(clear_disk=True)
                    AStar3DPlanner.clear_grid_cache()

                ep_seed = int(ep_spec["seed"])
                ep_mode = str(ep_spec["scenario_mode"])
                noise_rng = np.random.RandomState(ep_seed + 991)
                starts_map = {j: np.asarray(ep_spec["starts"][j], dtype=np.float32) for j in range(env.num_uavs)}
                goals_map = {j: np.asarray(ep_spec["goals"][j], dtype=np.float32) for j in range(env.num_uavs)}
                t_ep_wall0 = time.perf_counter()
                obs, state = env.reset(
                    seed=ep_seed,
                    scenario_mode=ep_mode,
                    start_positions=starts_map,
                    goal_positions=goals_map,
                    obstacles=ep_spec["obstacles"],
                )
                if is_classical:
                    agent_or_base.reset()

                save_this_traj = (ckpt_idx == 0 and ep_idx in traj_episode_indices)
                meta_key = f"{method}::{ep_seed}"
                if save_this_traj:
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
                        "reference_paths": _extract_reference_paths(env, agent_or_base),
                    }
                    peer_dists0 = _fleet_min_peer_dists(env)
                    for j in range(env.num_uavs):
                        v0 = env.velocities[j]
                        traj_rows.append({
                            "method": method, "preset": args.preset, "scenario_mode": ep_mode,
                            "episode_seed": ep_seed, "step": 0, "uav_id": j,
                            "x": round(float(env.positions[j][0]), 4),
                            "y": round(float(env.positions[j][1]), 4),
                            "z": round(float(env.positions[j][2]), 4),
                            "vx": round(float(v0[0]), 4),
                            "vy": round(float(v0[1]), 4),
                            "vz": round(float(v0[2]), 4),
                            "speed": round(float(np.linalg.norm(v0)), 4),
                            "goal_x": round(float(env.stations[j][0]), 4),
                            "goal_y": round(float(env.stations[j][1]), 4),
                            "goal_z": round(float(env.stations[j][2]), 4),
                            "reach_tolerance": ep_spec["reach_tolerance"],
                            "obstacle_margin": ep_spec["obstacle_margin"],
                            "min_peer_dist_m": peer_dists0[j],
                            "step_interventions": 0,
                            "arrived": 0,
                        })

                ep_obs_cols = ep_peer_cols = 0
                ep_phys_obs_cols = ep_phys_peer_cols = 0
                ep_margin_viols = ep_prev_cols = 0
                ep_vel_viols = ep_acc_viols = ep_emerg_brake = 0
                ep_max_speed = ep_max_accel = 0.0
                ep_min_obs_c, ep_min_peer_d = float("inf"), float("inf")
                inf_times_ms: List[float] = []
                neural_inf_times_ms: List[float] = []
                ref_tracker_times_ms: List[float] = []
                safety_filter_times_ms: List[float] = []
                obs_build_times_ms: List[float] = []
                step_replan_times_ms: List[float] = []
                step_physics_times_ms: List[float] = []
                full_step_times_ms: List[float] = []
                ref_action_norms: List[float] = []
                learned_corr_norms: List[float] = []
                weighted_corr_norms: List[float] = []
                is_guided = isinstance(env, AStarGuidedEnv)
                last_info: Dict[str, Any] = {}

                for step_idx in range(env.episode_length):
                    _sync_cuda_if_needed(getattr(agent_or_base, "device", args.device))
                    t_step_outer0 = time.perf_counter()
                    t_inf0 = time.perf_counter()
                    if is_classical and classical_base is not None:
                        actions = classical_base.select_actions(obs)
                    elif mode_tag == "zero":
                        actions = {j: np.zeros(3, dtype=np.float32) for j in range(env.num_uavs)}
                    elif mode_tag == "random":
                        actions = {j: noise_rng.uniform(-1.0, 1.0, size=3).astype(np.float32) for j in range(env.num_uavs)}
                    elif method == "cppo":
                        actions, _, _ = rl_agent.select_actions(state, deterministic=True)
                    elif method == "maddpg":
                        actions = rl_agent.select_actions(obs, deterministic=True)
                    else:
                        actions, _ = rl_agent.select_actions(obs, deterministic=True)
                    _sync_cuda_if_needed(getattr(agent_or_base, "device", args.device))
                    raw_select_ms = (time.perf_counter() - t_inf0) * 1000.0
                    class_replan_ms = float(getattr(agent_or_base, "last_step_replan_ms", 0.0)) if is_classical else 0.0
                    pure_select_ms = max(0.0, raw_select_ms - class_replan_ms)

                    prev_total_iv = int(env.episode_interventions)
                    obs, state, _, done, last_info = env.step(actions)
                    _sync_cuda_if_needed(getattr(agent_or_base, "device", args.device))
                    full_step_ms = (time.perf_counter() - t_step_outer0) * 1000.0
                    full_step_times_ms.append(full_step_ms)

                    step_iv = max(0, int(env.episode_interventions) - prev_total_iv)
                    if save_this_traj and not traj_meta_records[meta_key].get("reference_paths"):
                        traj_meta_records[meta_key]["reference_paths"] = _extract_reference_paths(env, agent_or_base)
                    safety_filter_times_ms.append(float(last_info.get("safety_filter_time_ms", 0.0)))
                    obs_build_times_ms.append(float(last_info.get("obs_build_time_ms", 0.0)))
                    step_physics_times_ms.append(float(last_info.get("step_physics_time_ms", 0.0)))
                    step_replan_times_ms.append(float(last_info.get("step_replan_time_ms", 0.0)) if is_guided else class_replan_ms)

                    if is_guided:
                        ref_ms = float(last_info.get("ref_tracker_time_ms", 0.0))
                        neural_inf_times_ms.append(pure_select_ms)
                        ref_tracker_times_ms.append(ref_ms)
                        inf_times_ms.append(pure_select_ms + ref_ms)
                        ref_action_norms.append(float(last_info.get("mean_ref_action_norm", 0.0)))
                        learned_corr_norms.append(float(last_info.get("mean_learned_correction_norm", 0.0)))
                        weighted_corr_norms.append(float(last_info.get("mean_weighted_correction_norm", 0.0)))
                    else:
                        inf_times_ms.append(pure_select_ms)
                        if method in ("mappo_pure", "ippo", "maddpg", "cppo"):
                            neural_inf_times_ms.append(pure_select_ms)
                        elif has_global_planner:
                            trk_ms = float(getattr(agent_or_base, "last_tracker_time_ms", pure_select_ms))
                            ref_tracker_times_ms.append(trk_ms if trk_ms > 0.0 or pure_select_ms == 0.0 else pure_select_ms)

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
                    step_peer_d = last_info.get("min_inter_uav_separation")
                    if step_peer_d is not None and math.isfinite(float(step_peer_d)):
                        ep_min_peer_d = min(ep_min_peer_d, float(step_peer_d))

                    if save_this_traj:
                        peer_dists = _fleet_min_peer_dists(env)
                        per_uav_iv = last_info.get("per_uav_interventions", {}) or {}
                        for j in range(env.num_uavs):
                            vj = env.velocities[j]
                            u_iv = int(per_uav_iv.get(j, step_iv))
                            traj_rows.append({
                                "method": method, "preset": args.preset, "scenario_mode": ep_mode,
                                "episode_seed": ep_seed, "step": step_idx + 1, "uav_id": j,
                                "x": round(float(env.positions[j][0]), 4),
                                "y": round(float(env.positions[j][1]), 4),
                                "z": round(float(env.positions[j][2]), 4),
                                "vx": round(float(vj[0]), 4),
                                "vy": round(float(vj[1]), 4),
                                "vz": round(float(vj[2]), 4),
                                "speed": round(float(np.linalg.norm(vj)), 4),
                                "goal_x": round(float(env.stations[j][0]), 4),
                                "goal_y": round(float(env.stations[j][1]), 4),
                                "goal_z": round(float(env.stations[j][2]), 4),
                                "reach_tolerance": ep_spec["reach_tolerance"],
                                "obstacle_margin": ep_spec["obstacle_margin"],
                                "min_peer_dist_m": peer_dists[j],
                                "step_interventions": u_iv,
                                "arrived": 1 if env.arrived_flags[j] else 0,
                            })
                    if done:
                        break
                if ep_min_obs_c == float("inf"):
                    ep_min_obs_c = 50.0
                if ep_min_peer_d == float("inf"):
                    ep_min_peer_d = float("nan")
                ep_wall_ms = (time.perf_counter() - t_ep_wall0) * 1000.0

                cold_ms: Optional[float] = None
                query_ms: Optional[float] = None
                replan_ms: Optional[float] = None
                total_plan_ms: Optional[float] = None
                mem_kb: Optional[float] = None
                cache_hit_pct: Optional[float] = None
                planned_len: Optional[float] = None
                abs_exp: Optional[int] = None
                fine_exp: Optional[int] = None
                replan_cnt: Optional[int] = None
                fb_rate: Optional[float] = None
                if is_guided:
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
                    cache_hit_pct = 100.0 if bool(getattr(agent_or_base, "static_cache_hit", False)) else 0.0
                    planned_len = float(sum(agent_or_base.planned_path_lengths.values()))
                    abs_exp = int(sum(agent_or_base.abstract_expansions.values()))
                    fine_exp = int(sum(agent_or_base.fine_expansions.values()))
                    replan_cnt = int(sum(agent_or_base.replanning_counts.values()))
                    fb_rate = 100.0 if any(agent_or_base.planning_fallbacks.values()) else 0.0
                elif method == "rrt_star":
                    total_plan_ms = float(sum(agent_or_base.planning_times.values()))
                    query_ms = float(sum(getattr(agent_or_base, "cached_query_times_ms", agent_or_base.planning_times).values()))
                    replan_ms = float(sum(getattr(agent_or_base, "replanning_times_ms", {}).values()))
                    planned_len = float(sum(
                        sum(np.linalg.norm(b - a) for a, b in zip(p, p[1:]))
                        for p in agent_or_base.cached_paths.values() if p and len(p) >= 2
                    ))
                    abs_exp = 0
                    fine_exp = int(sum(agent_or_base.node_expansions.values()))
                    replan_cnt = int(sum(agent_or_base.replanning_counts.values()))
                    fb_rate = 100.0 if any(getattr(agent_or_base, "planning_fallbacks", {}).values()) else 0.0

                cache_src = "n/a"
                if is_guided and hasattr(env, "planner"):
                    cache_src = str(getattr(env.planner, "cache_source", "ram" if env.static_cache_hit else "none"))
                elif method in ("astar", "hpa", "astar_orca") and getattr(agent_or_base, "planner", None) is not None:
                    cache_src = str(getattr(agent_or_base.planner, "cache_source", "ram" if agent_or_base.static_cache_hit else "none"))

                exec_len = float(sum(env.total_path_length.values()))
                straight_len = float(sum(np.linalg.norm(env.stations[j] - env.start_positions[j]) for j in range(env.num_uavs)))
                feasible_len = float(ep_spec.get("nominal_feasible_path_length_m") or straight_len)
                if feasible_len <= 1e-4:
                    feasible_len = straight_len
                path_ratio = (exec_len / planned_len) if (planned_len is not None and planned_len > 1e-4) else None
                detour_ratio = exec_len / max(1e-4, straight_len)

                actual_cols = ep_obs_cols + ep_peer_cols
                phys_cols = ep_phys_obs_cols + ep_phys_peer_cols
                con_viols = ep_vel_viols + ep_acc_viols

                fleet_arrived = bool(last_info.get("fleet_arrived", False))
                clean_succ = bool(last_info.get("collision_free_fleet_success", False))
                phys_clean_succ = bool(last_info.get("physical_collision_free_fleet_success", False))
                strict_succ = bool(
                    fleet_arrived
                    and actual_cols == 0
                    and phys_cols == 0
                    and ep_margin_viols == 0
                    and ep_vel_viols == 0
                    and ep_acc_viols == 0
                )
                spl = min(1.0, feasible_len / max(exec_len, feasible_len)) if (strict_succ and feasible_len > 1e-4) else 0.0
                sw_straight_eff = min(1.0, straight_len / max(exec_len, straight_len)) if (strict_succ and straight_len > 1e-4) else 0.0

                arr_steps = [s for s in env.first_arrival_steps.values() if s is not None]
                mean_arr_t = float(np.mean(arr_steps)) * cfg.physics.delta_t if arr_steps else None
                fleet_comp_t = last_info.get("fleet_completion_time_s")
                mean_smooth = float(np.mean(list(env.cumulative_jerk_sum.values()))) / max(1, env.current_step)
                fleet_energy_j = float(sum(env.cumulative_prop_energy.values()))
                energy_goal_j = float(sum(env.energy_to_goal.values()))

                mean_local_ms = float(np.mean(inf_times_ms)) if inf_times_ms else 0.0
                mean_neural_ms = float(np.mean(neural_inf_times_ms)) if neural_inf_times_ms else None
                mean_tracker_ms = float(np.mean(ref_tracker_times_ms)) if ref_tracker_times_ms else None
                mean_sf_ms = float(np.mean(safety_filter_times_ms)) if safety_filter_times_ms else 0.0
                mean_obs_build_ms = float(np.mean(obs_build_times_ms)) if obs_build_times_ms else 0.0
                mean_step_replan_ms = float(np.mean(step_replan_times_ms)) if step_replan_times_ms else 0.0
                mean_step_physics_ms = float(np.mean(step_physics_times_ms)) if step_physics_times_ms else 0.0
                decision_plus_sf_ms = mean_local_ms + mean_sf_ms
                mean_ctrl_step_ms = float(np.mean(full_step_times_ms)) if full_step_times_ms else decision_plus_sf_ms
                p95_ctrl_step_ms = float(np.percentile(full_step_times_ms, 95)) if full_step_times_ms else 0.0
                max_ctrl_step_ms = float(np.max(full_step_times_ms)) if full_step_times_ms else 0.0
                ep_misses_500 = sum(1 for x in full_step_times_ms if x > 500.0)

                mean_ref_n = float(np.mean(ref_action_norms)) if ref_action_norms else None
                mean_lcorr_n = float(np.mean(learned_corr_norms)) if learned_corr_norms else None
                mean_wcorr_n = float(np.mean(weighted_corr_norms)) if weighted_corr_norms else None
                corr_ratio = (
                    (mean_wcorr_n / mean_ref_n)
                    if (mean_wcorr_n is not None and mean_ref_n is not None and mean_ref_n > 1e-6)
                    else None
                )
                plan_per_uav_ms = (total_plan_ms / max(1, env.num_uavs)) if total_plan_ms is not None else None
                plan_with_prep_ms = (
                    ((cold_ms if cold_ms is not None else 0.0) + total_plan_ms)
                    if total_plan_ms is not None
                    else None
                )

                ep_rows.append({
                    "method": method,
                    "label": label,
                    "num_uavs": int(env.num_uavs),
                    "preset": args.preset,
                    "scenario_mode": ep_mode,
                    "episode_seed": ep_seed,
                    "interaction_difficulty": ep_spec.get("interaction_difficulty", ""),
                    "predicted_conflicting_pairs": ep_spec.get("predicted_conflicting_pairs", ""),
                    "predicted_min_inter_uav_dist_m": ep_spec.get("predicted_min_inter_uav_dist_m", ""),
                    "predicted_peer_sensing_pct": ep_spec.get("predicted_peer_sensing_pct", ""),
                    "cache_source": cache_src,
                    "checkpoint_sha256": ckpt_meta.get("checkpoint_sha256") or "",
                    "train_seed": ckpt_meta.get("train_seed") if ckpt_meta.get("train_seed") is not None else "",
                    "train_env_steps": ckpt_meta.get("train_env_steps") if ckpt_meta.get("train_env_steps") is not None else "",
                    "git_commit": prov.get("git_commit") or "",
                    "fleet_success_pct": 100.0 if strict_succ else 0.0,
                    "collision_free_fleet_success_pct": 100.0 if clean_succ else 0.0,
                    "strict_fleet_success_pct": 100.0 if strict_succ else 0.0,
                    "fleet_arrived_pct": 100.0 if fleet_arrived else 0.0,
                    "physical_collision_free_success_pct": 100.0 if phys_clean_succ else 0.0,
                    "deadlock_timeout_pct": 0.0 if fleet_arrived else 100.0,
                    "individual_arrival_pct": round(float(last_info.get("final_arrival_rate", 0.0)), 2),
                    "spl": round(spl, 4),
                    "sw_straight_efficiency": round(sw_straight_eff, 4),
                    "mean_arrival_time_s": round(mean_arr_t, 3) if mean_arr_t is not None else "",
                    "fleet_mission_completion_time_s": round(float(fleet_comp_t), 3) if fleet_comp_t is not None else "",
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
                    "min_inter_uav_separation_m": round(ep_min_peer_d, 3) if math.isfinite(ep_min_peer_d) else "",
                    "planned_path_length_m": round(planned_len, 2) if planned_len is not None else "",
                    "executed_path_length_m": round(exec_len, 2),
                    "succ_only_executed_path_length_m": round(exec_len, 2) if strict_succ else "",
                    "path_length_ratio": round(path_ratio, 4) if path_ratio is not None else "",
                    "detour_ratio": round(detour_ratio, 4),
                    "succ_only_detour_ratio": round(detour_ratio, 4) if strict_succ else "",
                    "fleet_propulsion_energy_j": round(fleet_energy_j, 2),
                    "succ_only_fleet_propulsion_energy_j": round(fleet_energy_j, 2) if strict_succ else "",
                    "energy_to_goal_j": round(energy_goal_j, 2),
                    "trajectory_smoothness": round(mean_smooth, 4),
                    "cold_start_prep_ms": round(cold_ms, 3) if cold_ms is not None else "",
                    "cached_query_time_ms": round(query_ms, 3) if query_ms is not None else "",
                    "replanning_latency_ms": round(replan_ms, 3) if replan_ms is not None else "",
                    "global_planning_time_ms": round(total_plan_ms, 3) if total_plan_ms is not None else "",
                    "global_planning_per_uav_ms": round(plan_per_uav_ms, 3) if plan_per_uav_ms is not None else "",
                    "total_planning_with_prep_ms": round(plan_with_prep_ms, 3) if plan_with_prep_ms is not None else "",
                    "graph_memory_kb": round(mem_kb, 2) if mem_kb is not None else "",
                    "static_cache_hit_pct": round(cache_hit_pct, 1) if cache_hit_pct is not None else "",
                    "local_inference_time_ms": round(mean_local_ms, 4),
                    "local_decision_per_uav_ms": round(mean_local_ms / max(1, env.num_uavs), 4),
                    "neural_inference_time_ms": round(mean_neural_ms, 4) if mean_neural_ms is not None else "",
                    "ref_tracker_time_ms": round(mean_tracker_ms, 4) if mean_tracker_ms is not None else "",
                    "obs_build_time_ms": round(mean_obs_build_ms, 4),
                    "step_replan_time_ms": round(mean_step_replan_ms, 4),
                    "safety_filter_time_ms": round(mean_sf_ms, 4),
                    "step_physics_time_ms": round(mean_step_physics_ms, 4),
                    "decision_plus_sf_time_ms": round(decision_plus_sf_ms, 4),
                    "fleet_control_step_time_ms": round(mean_ctrl_step_ms, 4),
                    "fleet_control_step_p95_ms": round(p95_ctrl_step_ms, 4),
                    "fleet_control_step_max_ms": round(max_ctrl_step_ms, 4),
                    "deadline_misses_500ms": int(ep_misses_500),
                    "eval_episode_wall_time_ms": round(ep_wall_ms, 3),
                    "mean_ref_action_norm": round(mean_ref_n, 4) if mean_ref_n is not None else "",
                    "mean_learned_correction_norm": round(mean_lcorr_n, 4) if mean_lcorr_n is not None else "",
                    "mean_weighted_correction_norm": round(mean_wcorr_n, 4) if mean_wcorr_n is not None else "",
                    "correction_to_ref_ratio": round(corr_ratio, 4) if corr_ratio is not None else "",
                    "abstract_expansions": abs_exp if abs_exp is not None else "",
                    "fine_expansions": fine_exp if fine_exp is not None else "",
                    "replanning_count": replan_cnt if replan_cnt is not None else "",
                    "fallback_pct": fb_rate if fb_rate is not None else "",
                    "steps": int(env.current_step),
                    "env_interactions": int(env.current_step) * int(env.num_uavs),
                })
        first_meta = seed_metas[0] if seed_metas else {}
        trained_metas = [
            m_it for m_it in seed_metas
            if mode_tag == "trained" and m_it.get("checkpoint_sha256")
        ]
        unique_seed_keys = {
            (m_it.get("train_seed"), m_it.get("checkpoint_sha256"))
            for m_it in trained_metas
        }
        method_provenance[method] = {
            "mode": mode_tag,
            "is_trained_rl": bool(len(trained_metas) > 0),
            "n_trained_seeds": len(unique_seed_keys) if trained_metas else 0,
            "n_unique_checkpoints": len({m_it.get("checkpoint_sha256") for m_it in trained_metas}) if trained_metas else 0,
            "cache_mode": eff_cache_mode,
            "checkpoint_path": ";".join(str(m.get("checkpoint_path")) for m in seed_metas if m.get("checkpoint_path")) or None,
            "checkpoint_sha256": ";".join(str(m.get("checkpoint_sha256")) for m in seed_metas if m.get("checkpoint_sha256")) or None,
            "train_seed": ";".join(str(m.get("train_seed")) for m in seed_metas if m.get("train_seed") is not None) or first_meta.get("train_seed"),
            "train_env_steps": ";".join(str(m.get("train_env_steps")) for m in seed_metas if m.get("train_env_steps") is not None) or first_meta.get("train_env_steps"),
            "train_episodes": ";".join(str(m.get("train_episodes")) for m in seed_metas if m.get("train_episodes") is not None) or first_meta.get("train_episodes"),
            "seed_checkpoints": seed_metas,
            "eval_wall_time_s": round(time.perf_counter() - t_method0, 3),
        }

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
        "fleet_success_pct", "collision_free_fleet_success_pct", "strict_fleet_success_pct", "fleet_arrived_pct",
        "physical_collision_free_success_pct", "deadlock_timeout_pct", "individual_arrival_pct", "spl", "sw_straight_efficiency",
        "mean_arrival_time_s", "fleet_mission_completion_time_s",
        "collision_rate_pct", "physical_collision_rate_pct",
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
        "replanning_latency_ms", "global_planning_time_ms", "global_planning_per_uav_ms",
        "total_planning_with_prep_ms", "graph_memory_kb", "static_cache_hit_pct",
        "local_inference_time_ms", "local_decision_per_uav_ms", "neural_inference_time_ms",
        "ref_tracker_time_ms", "obs_build_time_ms", "step_replan_time_ms",
        "safety_filter_time_ms", "step_physics_time_ms", "decision_plus_sf_time_ms",
        "fleet_control_step_time_ms", "fleet_control_step_p95_ms", "fleet_control_step_max_ms", "deadline_misses_500ms",
        "eval_episode_wall_time_ms",
        "mean_ref_action_norm", "mean_learned_correction_norm", "mean_weighted_correction_norm", "correction_to_ref_ratio",
        "abstract_expansions", "fine_expansions", "replanning_count", "fallback_pct",
    ]
    summary_rows: List[Dict[str, Any]] = []
    for method in args.methods:
        sub = [r for r in ep_rows if r["method"] == method]
        if not sub:
            continue
        n_succ = sum(1 for r in sub if float(r["strict_fleet_success_pct"]) >= 99.9)
        m_prov = method_provenance.get(method, {})
        total_eval_steps = sum(int(r["steps"]) for r in sub)
        total_eval_inter = sum(int(r["env_interactions"]) for r in sub)
        ckpt_hashes_in_sub = list(dict.fromkeys(str(r.get("checkpoint_sha256") or "") for r in sub if str(r.get("checkpoint_sha256") or "")))
        n_seed_clusters = len(ckpt_hashes_in_sub)
        n_unique_missions = len({(str(r.get("scenario_mode", "")), int(r.get("episode_seed", 0))) for r in sub})
        stat_mode = "seed_clustered_t" if n_seed_clusters > 1 else "mission_level"

        row: Dict[str, Any] = {
            "method": method,
            "label": sub[0]["label"],
            "num_uavs": int(args.num_uavs),
            "preset": args.preset,
            "scenario_mode": args.scenario_mode,
            "cache_mode": eff_cache_mode,
            "stat_aggregation_mode": stat_mode,
            "n_episodes": len(sub),
            "n_unique_test_missions": n_unique_missions,
            "n_seed_clusters": n_seed_clusters,
            "n_successful_episodes": n_succ,
            "n_failed_episodes": len(sub) - n_succ,
            "test_base_seed": args.base_seed,
            "test_env_steps": total_eval_steps,
            "test_env_interactions": total_eval_inter,
            "eval_wall_time_s": m_prov.get("eval_wall_time_s", ""),
            "checkpoint_path": m_prov.get("checkpoint_path") or "",
            "checkpoint_sha256": m_prov.get("checkpoint_sha256") or "",
            "train_seed": m_prov.get("train_seed") if m_prov.get("train_seed") is not None else "",
            "train_episodes": m_prov.get("train_episodes") if m_prov.get("train_episodes") is not None else "",
            "train_env_steps": m_prov.get("train_env_steps") if m_prov.get("train_env_steps") is not None else "",
            "git_commit": prov.get("git_commit") or "",
        }
        for mk in metric_keys:
            vals = [float(r[mk]) for r in sub if r[mk] != ""]
            if n_seed_clusters > 1:
                seed_vals: List[float] = []
                for ck_h in ckpt_hashes_in_sub:
                    c_vals = [float(r[mk]) for r in sub if str(r.get("checkpoint_sha256") or "") == ck_h and r[mk] != ""]
                    if c_vals:
                        seed_vals.append(float(np.mean(c_vals)))
                m_s, s_s, ci_s = _cluster_seed_stats(seed_vals)
                _, pooled_s, _ = _mean_std_ci(vals)
                row[f"{mk}_mean"] = round(m_s, 4) if not math.isnan(m_s) else ""
                row[f"{mk}_std"] = round(s_s, 4) if not math.isnan(s_s) else ""
                row[f"{mk}_pooled_std"] = round(pooled_s, 4) if not math.isnan(pooled_s) else ""
                row[f"{mk}_ci95"] = round(ci_s, 4) if not math.isnan(ci_s) else ""
                if mk in BINOMIAL_RATE_KEYS:
                    row[f"{mk}_ci95_low"] = round(max(0.0, m_s - ci_s), 4) if not (math.isnan(m_s) or math.isnan(ci_s)) else ""
                    row[f"{mk}_ci95_high"] = round(min(100.0, m_s + ci_s), 4) if not (math.isnan(m_s) or math.isnan(ci_s)) else ""
            elif mk in BINOMIAL_RATE_KEYS and vals:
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

        print("\n" + "=" * 114)
        print(f" BENCHMARK SUMMARY ({args.preset} / {args.scenario_mode}, N={args.num_uavs}, n={args.num_episodes} seeds)")
        print("=" * 114)
        print(
            f" {'Method':<28s} | {'Clean%':>6s} | {'Arr%':>6s} | {'SPL':>5s} | {'Cols':>5s} | "
            f"{'MinC(m)':>7s} | {'Query(ms)':>9s} | {'Cold(ms)':>8s} | {'Local(ms)':>9s} | {'SF(ms)':>7s}"
        )
        print("-" * 114)
        for r in summary_rows:
            print(
                f" {r['label']:<28.28s} | {float(r['collision_free_fleet_success_pct_mean']):6.1f} | "
                f"{float(r['fleet_arrived_pct_mean']):6.1f} | {float(r['spl_mean']):5.3f} | "
                f"{float(r['actual_collisions_mean']):5.2f} | "
                f"{_fmt_num_or_na(r['min_obstacle_clearance_m_mean'], 7, '.2f')} | "
                f"{_fmt_num_or_na(r['cached_query_time_ms_mean'], 9, '.2f')} | "
                f"{_fmt_num_or_na(r['cold_start_prep_ms_mean'], 8, '.2f')} | "
                f"{_fmt_num_or_na(r['local_inference_time_ms_mean'], 9, '.3f')} | "
                f"{_fmt_num_or_na(r['safety_filter_time_ms_mean'], 7, '.3f')}"
            )
        print("=" * 114)

    pub_blockers: List[str] = []
    if getattr(args, "allow_untrained_smoke", False):
        pub_blockers.append("allow_untrained_smoke enabled")
    if getattr(args, "allow_infeasible_episodes", False):
        pub_blockers.append("allow_infeasible_episodes enabled")
    if getattr(args, "disable_safety_filter", False):
        pub_blockers.append("safety_filter disabled")
    if any(not ep.get("feasibility_verified", False) for ep in scenario_episodes):
        pub_blockers.append("infeasible mission(s) in manifest")
    for m_k, m_info in method_provenance.items():
        if m_info.get("mode") in ("untrained", "zero", "random") and m_k in ("mappo_pure", "ippo", "maddpg", "cppo"):
            pub_blockers.append(f"{m_k}: untrained weights")
        if m_info.get("mode") == "trained":
            for sc in m_info.get("seed_checkpoints", []):
                ep_tr = sc.get("train_episodes")
                if ep_tr is not None and int(ep_tr) < 50:
                    pub_blockers.append(f"{m_k}: smoke checkpoint ({ep_tr} ep)")

    manifest = {
        "schema_version": "nav_only_v1",
        **prov,
        "cache_mode": eff_cache_mode,
        "publication_ready": len(pub_blockers) == 0,
        "publication_blockers": pub_blockers,
        "is_heldout_preset": str(args.preset).startswith("heldout"),
        "scenario_manifest_sha256": scenario_manifest_sha,
        "all_missions_feasible": all(bool(ep.get("feasibility_verified", False)) for ep in scenario_episodes),
        "args": vars(args),
        "config": asdict(last_cfg) if last_cfg is not None else None,
        "test_seeds": test_seeds,
        "interaction_difficulty_breakdown": {
            lvl: sum(1 for ep in scenario_episodes if ep.get("interaction_difficulty") == lvl)
            for lvl in ("low", "medium", "high")
        },
        "scenario_manifest_json": manifest_scenarios_json,
        "method_provenance": method_provenance,
        "checkpoint_hashes": {
            k: [_file_sha256(p) for p in ckpt_lists.get(k, [])]
            for k in ckpt_map
            if ckpt_lists.get(k)
        },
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
    p.add_argument("--ckpt_mappo_pure", nargs="+", default=None)
    p.add_argument("--ckpt_ippo", nargs="+", default=None)
    p.add_argument("--ckpt_maddpg", nargs="+", default=None)
    p.add_argument("--ckpt_cppo", nargs="+", default=None)
    p.add_argument("--ckpt_astar_mappo", nargs="+", default=None)
    p.add_argument("--ckpt_hpa_mappo", nargs="+", default=None)
    p.add_argument("--allow_untrained_smoke", action="store_true")
    p.add_argument("--allow_infeasible_episodes", action="store_true", help="Testing-only opt-in to retain short-horizon infeasible episodes")
    p.add_argument("--publication_strict", action="store_true", help="Fail closed if smoke/untrained/duplicate checkpoints or infeasible episodes are present")
    p.add_argument("--cache_mode", choices=["isolated_amortized", "cold", "warm"], default="isolated_amortized", help="Per-method cache isolation condition")
    p.add_argument("--force_cold_start", action="store_true", help="Clear HPA*/A* static map caches before each episode (equivalent to --cache_mode cold)")
    p.add_argument("--disable_safety_filter", action="store_true", help="Ablation-only toggle to disable SafetyFilter enforcement")
    p.add_argument("--output_dir", type=str, default="results/nav_only")
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args(argv)


if __name__ == "__main__":
    run_benchmark(parse_args())
