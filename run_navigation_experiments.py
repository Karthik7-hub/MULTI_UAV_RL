"""Multi-Scenario Navigation Suite: Classical Planners & HPA* + MAPPO Ablations.

Evaluates 3D Portal HPA*, Flat 3D A*, 3D RRT*, 3D SAPF (and optional trained
MAPPO / HPA*+MAPPO checkpoints) across diverse airspace presets (`benchmark`,
`metropolis`, `chokepoint`, `canyon`, `maze`, `spheres`) and multi-UAV scenarios,
logging planning expansions, caching speedups, fallback rates, and safety metrics.
"""

import argparse
import csv
import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence
import numpy as np

from config import ENV_PRESETS, UAVPhysicsConfig
from env.geometry import compile_obstacle_table, is_point_valid_3d
from evaluate import _mean_std_ci, parse_args as eval_parse_args, run_benchmark
from models.astar import AStar3DPlanner
from models.hpa import HierarchicalAStar
from models.rrt_star import RRTStar3DPlanner


DEFAULT_PRESETS = ["benchmark", "metropolis", "chokepoint", "canyon", "maze", "spheres"]


def _ckpt_list(raw: Any) -> List[str]:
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


def run_experiments(args: argparse.Namespace) -> str:
    os.makedirs(args.output_dir, exist_ok=True)
    all_summaries: List[Dict[str, Any]] = []

    for preset in args.presets:
        sub_out = os.path.join(args.output_dir, "scenarios", preset)
        eval_argv = [
            "--methods", *args.methods,
            "--preset", preset,
            "--scenario_mode", args.scenario_mode,
            "--num_episodes", str(args.num_episodes),
            "--episode_length", str(args.episode_length),
            "--base_seed", str(args.base_seed),
            "--num_uavs", str(args.num_uavs),
            "--region_size", str(args.region_size),
            "--voxel_res", str(args.voxel_res),
            "--sensing_radius", str(args.sensing_radius),
            "--residual_weight", str(args.residual_weight),
            "--residual_max_ratio", str(args.residual_max_ratio),
            "--residual_mode", str(args.residual_mode),
            "--output_dir", sub_out,
            "--device", args.device,
        ]
        if args.allow_single_uav_diagnostic:
            eval_argv.append("--allow_single_uav_diagnostic")
        for flag, raw_ck in (
            ("--ckpt_hpa_mappo", args.ckpt_hpa_mappo),
            ("--ckpt_astar_mappo", args.ckpt_astar_mappo),
            ("--ckpt_mappo_pure", args.ckpt_mappo_pure),
            ("--ckpt_ippo", args.ckpt_ippo),
            ("--ckpt_maddpg", args.ckpt_maddpg),
            ("--ckpt_cppo", args.ckpt_cppo),
        ):
            ck_list = _ckpt_list(raw_ck)
            if ck_list:
                eval_argv.extend([flag, *ck_list])
        if args.allow_untrained_smoke:
            eval_argv.append("--allow_untrained_smoke")
        if getattr(args, "allow_infeasible_episodes", False):
            eval_argv.append("--allow_infeasible_episodes")
        if getattr(args, "publication_strict", False):
            eval_argv.append("--publication_strict")
        if getattr(args, "cache_mode", None):
            eval_argv.extend(["--cache_mode", str(args.cache_mode)])

        _, sum_csv, _ = run_benchmark(eval_parse_args(eval_argv))
        if os.path.exists(sum_csv):
            with open(sum_csv, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    all_summaries.append(row)

    agg_csv = os.path.join(args.output_dir, "multi_scenario_summary.csv")
    if all_summaries:
        fieldnames = list(dict.fromkeys(k for row in all_summaries for k in row.keys()))
        with open(agg_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(all_summaries)
        print(f"[Experiments] Saved combined multi-scenario summary -> {agg_csv}")
    return agg_csv


def _sample_route_pair_at_distance(
    rng: np.random.RandomState,
    bounds: tuple,
    obstacles: List[Any],
    target_dist: float,
    margin: float,
) -> tuple:
    x0, x1, y0, y1, z0, z1 = bounds
    obs_table = compile_obstacle_table(obstacles)
    pad = 15.0
    for _ in range(400):
        sx = float(rng.uniform(x0 + pad, x1 - pad))
        sy = float(rng.uniform(y0 + pad, y1 - pad))
        sz = float(rng.uniform(max(z0 + 15.0, 20.0), min(z1 - 15.0, 75.0)))
        sp = np.array([sx, sy, sz], dtype=np.float32)
        if not is_point_valid_3d(sp, obs_table, bounds=bounds, margin=margin):
            continue
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        dz = float(rng.uniform(-10.0, 10.0))
        gx = sx + target_dist * math.cos(ang)
        gy = sy + target_dist * math.sin(ang)
        gz = float(np.clip(sz + dz, z0 + 15.0, z1 - 15.0))
        gp = np.array([gx, gy, gz], dtype=np.float32)
        if gx < x0 + pad or gx > x1 - pad or gy < y0 + pad or gy > y1 - pad:
            continue
        if is_point_valid_3d(gp, obs_table, bounds=bounds, margin=margin):
            return sp, gp
    # Deterministic diagonal fallback
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    half = min(0.42 * (x1 - x0), 0.48 * target_dist / math.sqrt(2.0))
    return (
        np.array([cx - half, cy - half, 45.0], dtype=np.float32),
        np.array([cx + half, cy + half, 55.0], dtype=np.float32),
    )


def _scaled_map_obstacles(span: float) -> List[Dict[str, Any]]:
    scale = span / 200.0
    raw_list = list(ENV_PRESETS["metropolis"])
    if span < 160.0:
        # Subsample inner/mid-ring buildings on compact arenas to preserve navigable corridors
        raw_list = raw_list[:8]
    out: List[Dict[str, Any]] = []
    for raw in raw_list:
        cx, cy, r, h = raw
        out.append({
            "type": "cylinder",
            "cx": round(float(cx) * scale, 2),
            "cy": round(float(cy) * scale, 2),
            "radius": round(max(4.0, float(r) * min(1.35, max(0.50, scale))), 2),
            "height": float(h),
        })
    return out


def run_planning_scalability(
    output_dir: str,
    voxel_res: float = 5.0,
    region_size: float = 25.0,
    n_routes: int = 3,
    seed: int = 91000,
) -> str:
    """Measures Flat A* vs Portal HPA* vs RRT* across distance, map size, and obstacle density."""
    os.makedirs(output_dir, exist_ok=True)
    p_cfg = UAVPhysicsConfig()
    eff_margin = (p_cfg.d_safe / 2.0) + p_cfg.obstacle_margin
    rng = np.random.RandomState(seed)

    ep_rows: List[Dict[str, Any]] = []
    planners_meta = [
        ("astar", "Flat 3D A*"),
        ("hpa", "Portal 3D HPA*"),
        ("rrt_star", "3D RRT*"),
    ]

    def _eval_route(
        axis: str,
        label: str,
        val: float,
        bounds: tuple,
        obstacles: List[Any],
        start: np.ndarray,
        goal: np.ndarray,
        route_idx: int,
    ) -> None:
        for method, disp_name in planners_meta:
            HierarchicalAStar.clear_cache(clear_disk=True)
            AStar3DPlanner.clear_grid_cache()
            if method == "astar":
                pl = AStar3DPlanner(
                    obstacles=obstacles, bounds=bounds, grid_res=voxel_res,
                    d_safe=p_cfg.d_safe, obstacle_margin=p_cfg.obstacle_margin,
                )
                cold_prep = float(pl.cold_start_prep_ms)
                path1, t_cold_q, _ = pl.plan_path_with_details(start, goal)
                exp = int(pl.last_expansions)
                pl_warm = AStar3DPlanner(
                    obstacles=obstacles, bounds=bounds, grid_res=voxel_res,
                    d_safe=p_cfg.d_safe, obstacle_margin=p_cfg.obstacle_margin,
                )
                path2, t_cached_q, _ = pl_warm.plan_path_with_details(start, goal)
                use_path = path2 if path2 is not None else path1
            elif method == "hpa":
                pl = HierarchicalAStar(
                    obstacles=obstacles, bounds=bounds, grid_res=voxel_res, region_size=region_size,
                    d_safe=p_cfg.d_safe, obstacle_margin=p_cfg.obstacle_margin, enable_disk_cache=False,
                )
                cold_prep = float(pl.cold_start_prep_ms)
                path1, t_cold_q, _ = pl.plan_path_with_details(start, goal)
                exp = int(pl.abstract_expansions + pl.fine_expansions)
                pl_warm = HierarchicalAStar(
                    obstacles=obstacles, bounds=bounds, grid_res=voxel_res, region_size=region_size,
                    d_safe=p_cfg.d_safe, obstacle_margin=p_cfg.obstacle_margin, enable_disk_cache=False,
                )
                path2, t_cached_q, _ = pl_warm.plan_path_with_details(start, goal)
                use_path = path2 if path2 is not None else path1
            else:
                pl = RRTStar3DPlanner(
                    obstacles=obstacles, bounds=bounds, d_safe=p_cfg.d_safe, obstacle_margin=p_cfg.obstacle_margin,
                )
                cold_prep = None
                use_path, t_cold_q, _ = pl.plan_path_with_details(start, goal, seed=seed + route_idx)
                t_cached_q = t_cold_q
                exp = int(pl.last_expansions)

            ok = bool(use_path is not None and len(use_path) >= 2)
            plen = float(sum(np.linalg.norm(b - a) for a, b in zip(use_path, use_path[1:]))) if ok else None
            ep_rows.append({
                "sweep_axis": axis,
                "sweep_label": label,
                "sweep_value": float(val),
                "route_idx": int(route_idx),
                "method": method,
                "label": disp_name,
                "cold_prep_ms": round(cold_prep, 3) if cold_prep is not None else "",
                "cold_query_ms": round(float(t_cold_q), 3),
                "cold_total_ms": round((cold_prep or 0.0) + float(t_cold_q), 3),
                "cached_query_ms": round(float(t_cached_q), 3),
                "expansions": exp,
                "path_length_m": round(plen, 2) if plen is not None else "",
                "success_pct": 100.0 if ok else 0.0,
            })

    # 1. Route Distance Sweep (260 x 260 x 100 urban map)
    dist_bounds = (0.0, 260.0, 0.0, 260.0, 0.0, 100.0)
    dist_obs = _scaled_map_obstacles(260.0)
    for d in (40.0, 80.0, 120.0, 160.0, 200.0):
        for r_idx in range(n_routes):
            sp, gp = _sample_route_pair_at_distance(rng, dist_bounds, dist_obs, d, eff_margin)
            _eval_route("distance", f"{int(d)} m", float(np.linalg.norm(gp - sp)), dist_bounds, dist_obs, sp, gp, r_idx)

    # 2. Map Size Sweep (100m, 200m, 300m, 400m square X-Y bounds)
    for span in (100.0, 200.0, 300.0, 400.0):
        mb = (0.0, span, 0.0, span, 0.0, 100.0)
        mobs = _scaled_map_obstacles(span)
        target_d = 0.65 * span * math.sqrt(2.0)
        for r_idx in range(n_routes):
            sp, gp = _sample_route_pair_at_distance(rng, mb, mobs, min(target_d, span * 0.85), eff_margin)
            _eval_route("map_size", f"{int(span)}x{int(span)} m", span, mb, mobs, sp, gp, r_idx)

    # 3. Obstacle Density Sweep (0..20 obstacles on 200x200x100)
    dens_bounds = (0.0, 200.0, 0.0, 200.0, 0.0, 100.0)
    for pname in ("empty", "single_obstacle", "benchmark", "eight_obstacles", "metropolis"):
        pobs = list(ENV_PRESETS[pname])
        for r_idx in range(n_routes):
            sp, gp = _sample_route_pair_at_distance(rng, dens_bounds, pobs, 120.0, eff_margin)
            _eval_route("density", f"{pname} ({len(pobs)})", float(len(pobs)), dens_bounds, pobs, sp, gp, r_idx)

    ep_csv = os.path.join(output_dir, "planning_scalability_episodes.csv")
    sum_csv = os.path.join(output_dir, "planning_scalability_summary.csv")
    if ep_rows:
        with open(ep_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(ep_rows[0].keys()))
            w.writeheader()
            w.writerows(ep_rows)

    sum_rows: List[Dict[str, Any]] = []
    seen_groups = list(dict.fromkeys((r["sweep_axis"], r["sweep_label"], r["method"]) for r in ep_rows))
    for axis, slabel, method in seen_groups:
        sub = [r for r in ep_rows if r["sweep_axis"] == axis and r["sweep_label"] == slabel and r["method"] == method]
        sval = float(np.mean([float(r["sweep_value"]) for r in sub]))
        cprep_vals = [float(r["cold_prep_ms"]) for r in sub if r["cold_prep_ms"] != ""]
        ctot_vals = [float(r["cold_total_ms"]) for r in sub]
        cq_vals = [float(r["cached_query_ms"]) for r in sub]
        exp_vals = [float(r["expansions"]) for r in sub]
        plen_vals = [float(r["path_length_m"]) for r in sub if r["path_length_m"] != ""]
        succ_vals = [float(r["success_pct"]) for r in sub]

        cp_m, _, _ = _mean_std_ci(cprep_vals)
        ct_m, _, ct_ci = _mean_std_ci(ctot_vals)
        cq_m, _, cq_ci = _mean_std_ci(cq_vals)
        ex_m, _, _ = _mean_std_ci(exp_vals)
        pl_m, _, _ = _mean_std_ci(plen_vals)
        su_m, _, _ = _mean_std_ci(succ_vals)
        sum_rows.append({
            "sweep_axis": axis,
            "sweep_label": slabel,
            "sweep_value": round(sval, 2),
            "method": method,
            "label": sub[0]["label"],
            "n_routes": len(sub),
            "cold_prep_ms_mean": round(cp_m, 3) if not math.isnan(cp_m) else "",
            "cold_total_ms_mean": round(ct_m, 3) if not math.isnan(ct_m) else "",
            "cold_total_ms_ci95": round(ct_ci, 3) if not math.isnan(ct_ci) else "",
            "cached_query_ms_mean": round(cq_m, 3) if not math.isnan(cq_m) else "",
            "cached_query_ms_ci95": round(cq_ci, 3) if not math.isnan(cq_ci) else "",
            "expansions_mean": round(ex_m, 1) if not math.isnan(ex_m) else "",
            "path_length_m_mean": round(pl_m, 2) if not math.isnan(pl_m) else "",
            "success_pct_mean": round(su_m, 1) if not math.isnan(su_m) else "",
        })
    if sum_rows:
        with open(sum_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
            w.writeheader()
            w.writerows(sum_rows)
        print(f"[Scalability] Saved planning scalability summary -> {sum_csv}")
    return sum_csv


def run_uav_count_scalability(
    args: argparse.Namespace,
    uav_counts: Sequence[int] = (4, 8, 12),
    methods: Sequence[str] = ("astar", "hpa", "astar_orca", "sapf", "rrt_star"),
    num_episodes: int = 4,
) -> str:
    """Evaluates multi-UAV scalability across N in {4, 8, 12} UAVs on matched scenarios."""
    rows_all: List[Dict[str, Any]] = []
    for n_uav in uav_counts:
        sub_out = os.path.join(args.output_dir, f"scalability_uav_{int(n_uav)}")
        eval_argv = [
            "--methods", *methods,
            "--preset", str(getattr(args, "scalability_preset", "benchmark")),
            "--scenario_mode", str(args.scenario_mode),
            "--num_episodes", str(int(num_episodes)),
            "--episode_length", str(args.episode_length),
            "--base_seed", str(args.base_seed),
            "--num_uavs", str(int(n_uav)),
            "--region_size", str(args.region_size),
            "--voxel_res", str(args.voxel_res),
            "--sensing_radius", str(args.sensing_radius),
            "--save_traj_episodes", "1",
            "--output_dir", sub_out,
            "--device", args.device,
        ]
        if getattr(args, "allow_infeasible_episodes", False):
            eval_argv.append("--allow_infeasible_episodes")
        if getattr(args, "cache_mode", None):
            eval_argv.extend(["--cache_mode", str(args.cache_mode)])
        _, sum_csv, _ = run_benchmark(eval_parse_args(eval_argv))
        if os.path.exists(sum_csv):
            with open(sum_csv, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    rows_all.append(row)

    out_csv = os.path.join(args.output_dir, "uav_count_scalability_summary.csv")
    if rows_all:
        fieldnames = list(dict.fromkeys(k for row in rows_all for k in row.keys()))
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows_all)
        print(f"[Scalability] Saved N-UAV scalability summary -> {out_csv}")
    return out_csv


def run_hpa_mappo_ablation(args: argparse.Namespace) -> str:
    """Controlled HPA* + Pure Pursuit vs Residual MAPPO ablations on identical scenarios."""
    abl_root = os.path.join(args.output_dir, "ablation")
    os.makedirs(abl_root, exist_ok=True)
    # Build one shared scenario manifest for exact scenario parity across all ablation arms
    man_args = eval_parse_args([
        "--methods", "hpa",
        "--preset", str(getattr(args, "ablation_preset", "benchmark")),
        "--scenario_mode", str(getattr(args, "ablation_scenario_mode", "diverse")),
        "--num_episodes", str(int(args.num_episodes)),
        "--episode_length", str(args.episode_length),
        "--base_seed", str(args.base_seed),
        "--num_uavs", str(args.num_uavs),
        "--voxel_res", str(args.voxel_res),
        "--output_dir", os.path.join(abl_root, "_manifest"),
    ] + (["--allow_infeasible_episodes"] if getattr(args, "allow_infeasible_episodes", False) else []))
    from evaluate import generate_scenario_manifest

    manifest_path = os.path.join(abl_root, "ablation_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as mf:
        json.dump({"schema_version": "nav_only_v1", "episodes": generate_scenario_manifest(man_args)}, mf, indent=2)

    arms = [
        ("hpa_no_filter", "hpa", "trained", True, "HPA* + Pure Pursuit (No Filter)"),
        ("hpa", "hpa", "trained", False, "HPA* + Pure Pursuit (Safety Filter)"),
        ("hpa_mappo_zero", "hpa_mappo", "zero", False, "HPA* + MAPPO (Zero Residual)"),
        ("hpa_mappo_random", "hpa_mappo", "random", False, "HPA* + MAPPO (Random Residual)"),
        ("hpa_mappo_untrained", "hpa_mappo", "untrained", False, "HPA* + MAPPO (Untrained Residual)"),
    ]
    hpa_ckpts = [p for p in _ckpt_list(args.ckpt_hpa_mappo) if os.path.exists(p)]
    if hpa_ckpts:
        arms.append(("hpa_mappo_trained", "hpa_mappo", "trained", False, "HPA* + MAPPO (Trained)"))
    arms.append(("astar_orca", "astar_orca", "trained", False, "3D A* + ORCA"))

    summary_all: List[Dict[str, Any]] = []
    for arm_key, method, res_mode, no_sf, display_lbl in arms:
        arm_dir = os.path.join(abl_root, arm_key)
        argv = [
            "--methods", method,
            "--preset", str(getattr(args, "ablation_preset", "benchmark")),
            "--scenario_mode", str(getattr(args, "ablation_scenario_mode", "diverse")),
            "--scenario_manifest", manifest_path,
            "--num_episodes", str(int(args.num_episodes)),
            "--episode_length", str(args.episode_length),
            "--base_seed", str(args.base_seed),
            "--num_uavs", str(args.num_uavs),
            "--region_size", str(args.region_size),
            "--voxel_res", str(args.voxel_res),
            "--sensing_radius", str(args.sensing_radius),
            "--residual_weight", str(args.residual_weight),
            "--residual_max_ratio", str(args.residual_max_ratio),
            "--residual_mode", res_mode,
            "--output_dir", arm_dir,
            "--device", args.device,
        ]
        if no_sf:
            argv.append("--disable_safety_filter")
        if method == "hpa_mappo" and res_mode == "trained" and hpa_ckpts:
            argv.extend(["--ckpt_hpa_mappo", *hpa_ckpts])
        if getattr(args, "allow_infeasible_episodes", False):
            argv.append("--allow_infeasible_episodes")
        if getattr(args, "cache_mode", None):
            argv.extend(["--cache_mode", str(args.cache_mode)])
        _, sum_csv, _ = run_benchmark(eval_parse_args(argv))
        if os.path.exists(sum_csv):
            with open(sum_csv, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    row["ablation_key"] = arm_key
                    row["label"] = display_lbl
                    summary_all.append(row)

    out_csv = os.path.join(args.output_dir, "ablation_summary.csv")
    if summary_all:
        fieldnames = list(dict.fromkeys(k for row in summary_all for k in row.keys()))
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(summary_all)
        print(f"[Ablation] Saved HPA* + MAPPO ablation summary -> {out_csv}")
    return out_csv


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-Scenario Navigation Experiments")
    p.add_argument("--presets", nargs="+", choices=list(ENV_PRESETS.keys()), default=DEFAULT_PRESETS)
    p.add_argument("--methods", nargs="+", default=["astar", "hpa", "astar_orca"])
    p.add_argument("--scenario_mode", type=str, default="diverse")
    p.add_argument("--num_episodes", type=int, default=20)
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
    p.add_argument("--ckpt_hpa_mappo", nargs="+", default=None)
    p.add_argument("--ckpt_astar_mappo", nargs="+", default=None)
    p.add_argument("--ckpt_mappo_pure", nargs="+", default=None)
    p.add_argument("--ckpt_ippo", nargs="+", default=None)
    p.add_argument("--ckpt_maddpg", nargs="+", default=None)
    p.add_argument("--ckpt_cppo", nargs="+", default=None)
    p.add_argument("--allow_untrained_smoke", action="store_true")
    p.add_argument("--allow_infeasible_episodes", action="store_true")
    p.add_argument("--publication_strict", action="store_true")
    p.add_argument("--cache_mode", choices=["isolated_amortized", "cold", "warm"], default="isolated_amortized")
    p.add_argument("--run_planning_scalability", action="store_true")
    p.add_argument("--run_uav_scalability", action="store_true")
    p.add_argument("--run_ablation", action="store_true")
    p.add_argument("--all_suites", action="store_true", help="Run scenario, planning scalability, N-UAV scalability, and ablation suites")
    p.add_argument("--uav_counts", nargs="+", type=int, default=[4, 8, 12])
    p.add_argument("--scalability_routes", type=int, default=5)
    p.add_argument("--scalability_episodes", type=int, default=8)
    p.add_argument("--scalability_preset", choices=list(ENV_PRESETS.keys()), default="benchmark")
    p.add_argument("--ablation_preset", choices=list(ENV_PRESETS.keys()), default="benchmark")
    p.add_argument("--ablation_scenario_mode", type=str, default="diverse")
    p.add_argument("--generate_plots", action="store_true")
    p.add_argument("--pdf", action="store_true")
    p.add_argument("--output_dir", type=str, default="results/nav_only")
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args(argv)


if __name__ == "__main__":
    cli_args = parse_args()
    out_csv = run_experiments(cli_args)
    if cli_args.all_suites or cli_args.run_planning_scalability:
        run_planning_scalability(
            cli_args.output_dir,
            voxel_res=cli_args.voxel_res,
            region_size=cli_args.region_size,
            n_routes=cli_args.scalability_routes,
            seed=cli_args.base_seed + 1000,
        )
    if cli_args.all_suites or cli_args.run_uav_scalability:
        uav_methods = [m for m in cli_args.methods if m in ("astar", "hpa", "astar_orca", "rrt_star", "sapf")] or ["astar", "hpa", "astar_orca", "sapf", "rrt_star"]
        run_uav_count_scalability(
            cli_args,
            uav_counts=cli_args.uav_counts,
            methods=uav_methods,
            num_episodes=cli_args.scalability_episodes,
        )
    if cli_args.all_suites or cli_args.run_ablation:
        run_hpa_mappo_ablation(cli_args)
    if getattr(cli_args, "generate_plots", False):
        from generate_publication_plots import generate_all

        generate_all(cli_args.output_dir, save_pdf=bool(getattr(cli_args, "pdf", False)))
