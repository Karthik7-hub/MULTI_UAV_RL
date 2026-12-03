"""Navigation-Only Publication Figure Generator (Strictly Derived from Real CSV Data).

Reads saved training logs (`<results_dir>/logs/*_training.csv`), multi-seed benchmark
summaries (`<results_dir>/benchmarks/benchmark_summary.csv`), multi-scenario results,
and raw trajectory traces (`benchmark_trajectories.csv`) without fabricating or
hardcoding any metrics.
"""

import argparse
import glob
import os
import re
import shutil
from typing import Dict, List, Optional
import pandas as pd

from config import UAVPhysicsConfig
from env.aerodynamics import AerodynamicsModel
from plots import (
    plot_2d_topdown_and_clearance,
    plot_3d_multi_uav_trajectories,
    plot_aerodynamic_power_curve,
    plot_arrival_and_fleet_success,
    plot_cold_start_vs_cached_planning,
    plot_cooperative_interaction_timelines,
    plot_energy_consumption,
    plot_hpa_mappo_ablation,
    plot_local_decision_latency,
    plot_min_inter_uav_separation,
    plot_min_obstacle_clearance,
    plot_mission_completion_time,
    plot_multi_algorithm_3d_comparison,
    plot_multi_method_benchmark,
    plot_multi_scenario_comparison,
    plot_multi_seed_convergence,
    plot_pareto_navigation_fronts,
    plot_path_length_and_spl,
    plot_planning_scalability_suite,
    plot_reward_decomposition,
    plot_safety_interventions_and_collisions,
    plot_scenario_metric_comparison,
    plot_training_convergence,
    plot_training_time_and_throughput,
    plot_uav_scalability_suite,
)


def _copy_to_primary(src_png: Optional[str], primary_dir: str, primary_name: str, save_pdf: bool) -> Optional[str]:
    if not src_png or not os.path.exists(src_png):
        return None
    dst_png = os.path.join(primary_dir, primary_name)
    shutil.copy2(src_png, dst_png)
    if save_pdf:
        src_pdf = os.path.splitext(src_png)[0] + ".pdf"
        dst_pdf = os.path.join(primary_dir, os.path.splitext(primary_name)[0] + ".pdf")
        if os.path.exists(src_pdf):
            shutil.copy2(src_pdf, dst_pdf)
    return dst_png


def generate_all(results_dir: str = "results/nav_only", save_pdf: bool = False) -> List[str]:
    fig_dir = os.path.join(results_dir, "figures")
    primary_dir = os.path.join(fig_dir, "primary")
    traj_dir = os.path.join(fig_dir, "trajectories")
    archive_dir = os.path.join(fig_dir, "archive")
    for d in (fig_dir, primary_dir, traj_dir, archive_dir):
        os.makedirs(d, exist_ok=True)
    generated: List[str] = []

    # 1. Exact analytical aerodynamic power curve -> diagnostic archive
    v_max_std = float(UAVPhysicsConfig().v_max)
    p_aero = plot_aerodynamic_power_curve(
        AerodynamicsModel(v_max=v_max_std),
        os.path.join(archive_dir, "aerodynamic_power_curve.png"),
        save_pdf=save_pdf,
    )
    generated.append(p_aero)

    # 2. All available training CSV curves in <results_dir>/logs -> diagnostic archive
    train_csvs = sorted(glob.glob(os.path.join(results_dir, "logs", "*_training.csv")))
    if train_csvs:
        csv_map: Dict[str, str] = {}
        seed_groups: Dict[str, List[str]] = {}
        for path in train_csvs:
            tag = os.path.basename(path).replace("_training.csv", "")
            csv_map[tag] = path
            base_tag = re.sub(r"_s\d+$", "", tag)
            seed_groups.setdefault(base_tag, []).append(path)
            out_rew = plot_reward_decomposition(
                path,
                os.path.join(archive_dir, f"reward_decomposition_{tag}.png"),
                save_pdf=save_pdf,
            )
            if out_rew:
                generated.append(out_rew)
        out_conv = plot_training_convergence(
            csv_map, os.path.join(archive_dir, "training_convergence_curves.png"), save_pdf=save_pdf
        )
        if out_conv:
            generated.append(out_conv)
        out_ms_conv = plot_multi_seed_convergence(
            seed_groups, os.path.join(archive_dir, "multi_seed_convergence.png"), save_pdf=save_pdf
        )
        if out_ms_conv:
            generated.append(out_ms_conv)
        out_t = plot_training_time_and_throughput(
            csv_map, os.path.join(archive_dir, "training_time_and_throughput.png"), save_pdf=save_pdf
        )
        if out_t:
            generated.append(out_t)

    # 3. Multi-method benchmark summary -> diagnostic archive + primary fallbacks
    sum_csv = os.path.join(results_dir, "benchmarks", "benchmark_summary.csv")
    ep_csv = os.path.join(results_dir, "benchmarks", "benchmark_episodes.csv")
    if os.path.exists(sum_csv):
        for fn, out_name in (
            (plot_multi_method_benchmark, "multi_method_benchmark.png"),
            (plot_pareto_navigation_fronts, "pareto_navigation_fronts.png"),
            (plot_cold_start_vs_cached_planning, "cold_start_vs_cached_planning.png"),
            (plot_arrival_and_fleet_success, "arrival_and_fleet_success.png"),
            (plot_path_length_and_spl, "path_length_and_spl.png"),
            (plot_mission_completion_time, "mission_completion_time.png"),
            (plot_energy_consumption, "energy_consumption.png"),
            (plot_local_decision_latency, "local_decision_latency.png"),
            (plot_safety_interventions_and_collisions, "safety_interventions_and_collisions.png"),
        ):
            res_p = fn(sum_csv, os.path.join(archive_dir, out_name), save_pdf=save_pdf)
            if res_p:
                generated.append(res_p)

    if os.path.exists(ep_csv):
        p_cfg = UAVPhysicsConfig()
        p_sep = plot_min_inter_uav_separation(
            ep_csv, os.path.join(archive_dir, "min_inter_uav_separation.png"), d_safe=float(p_cfg.d_safe), save_pdf=save_pdf
        )
        if p_sep:
            generated.append(p_sep)
        p_clr = plot_min_obstacle_clearance(
            ep_csv, os.path.join(archive_dir, "min_obstacle_clearance.png"), obstacle_margin=float(p_cfg.obstacle_margin), save_pdf=save_pdf
        )
        if p_clr:
            generated.append(p_clr)

    # 3b. Planning scalability, N-UAV scalability & HPA* + MAPPO ablation suites
    plan_scal_csv = os.path.join(results_dir, "planning_scalability_summary.csv")
    if os.path.exists(plan_scal_csv):
        generated.extend(plot_planning_scalability_suite(plan_scal_csv, archive_dir, save_pdf=save_pdf))

    uav_scal_csv = os.path.join(results_dir, "uav_count_scalability_summary.csv")
    if os.path.exists(uav_scal_csv):
        generated.extend(plot_uav_scalability_suite(uav_scal_csv, archive_dir, save_pdf=save_pdf))

    abl_csv = os.path.join(results_dir, "ablation_summary.csv")
    if os.path.exists(abl_csv):
        p_abl = plot_hpa_mappo_ablation(abl_csv, os.path.join(archive_dir, "hpa_mappo_ablation.png"), save_pdf=save_pdf)
        if p_abl:
            generated.append(p_abl)

    # 4. Multi-scenario comparison & scenario-level primary plots
    multi_csv = os.path.join(results_dir, "multi_scenario_summary.csv")
    has_multi = False
    if os.path.exists(multi_csv):
        out_m = plot_multi_scenario_comparison(
            multi_csv, os.path.join(archive_dir, "multi_scenario_comparison.png"), save_pdf=save_pdf
        )
        if out_m:
            generated.append(out_m)
        m_df = pd.read_csv(multi_csv)
        has_multi = len(m_df) > 0 and "preset" in m_df.columns and m_df["preset"].nunique() >= 2

    # Curate ONLY the 8 primary figures into <results_dir>/figures/primary/
    for src_rel, pri_name in (
        ("planning_latency_vs_distance.png", "01_planning_latency_vs_distance.png"),
        ("planning_latency_vs_map_size.png", "02_planning_scalability_vs_map_size.png"),
        ("fleet_planning_time_vs_uav_count.png", "03_fleet_planning_time_vs_uav_count.png"),
        ("fleet_success_vs_uav_count.png", "04_fleet_success_vs_uav_count.png"),
    ):
        cp = _copy_to_primary(os.path.join(archive_dir, src_rel), primary_dir, pri_name, save_pdf)
        if cp:
            generated.append(cp)

    if has_multi:
        p05 = plot_scenario_metric_comparison(
            multi_csv,
            "fleet_mission_completion_time_s_mean",
            "Fleet Completion Time (s)",
            "Fleet Mission Completion Time Across Scenarios (N/A on 0% Fleet Success)",
            os.path.join(primary_dir, "05_mission_completion_time.png"),
            scale=1.0,
            mask_zero_success=True,
            save_pdf=save_pdf,
        )
        p06 = plot_scenario_metric_comparison(
            multi_csv,
            "succ_only_fleet_propulsion_energy_j_mean",
            "Successful-Mission Propulsion Energy (kJ)",
            "Fleet Propulsion Energy Across Scenarios (Successful Missions Only)",
            os.path.join(primary_dir, "06_energy_consumption.png"),
            scale=1e-3,
            mask_zero_success=True,
            save_pdf=save_pdf,
        )
        p07 = plot_scenario_metric_comparison(
            multi_csv,
            "safety_interventions_mean",
            "Mean SafetyFilter Interventions / Episode",
            "SafetyFilter Interventions Across Scenarios",
            os.path.join(primary_dir, "07_safety_interventions.png"),
            scale=1.0,
            mask_zero_success=False,
            save_pdf=save_pdf,
        )
        for pp in (p05, p06, p07):
            if pp:
                generated.append(pp)
    else:
        for src_rel, pri_name in (
            ("mission_completion_time.png", "05_mission_completion_time.png"),
            ("energy_consumption.png", "06_energy_consumption.png"),
            ("safety_interventions_and_collisions.png", "07_safety_interventions.png"),
        ):
            cp = _copy_to_primary(os.path.join(archive_dir, src_rel), primary_dir, pri_name, save_pdf)
            if cp:
                generated.append(cp)

    cp08 = _copy_to_primary(os.path.join(archive_dir, "hpa_mappo_ablation.png"), primary_dir, "08_hpa_mappo_ablation.png", save_pdf)
    if cp08:
        generated.append(cp08)

    # 5. Supporting 3D multi-UAV trajectory figures (separate folder) + 2D diagnostic archive
    traj_csv = os.path.join(results_dir, "benchmarks", "benchmark_trajectories.csv")
    if os.path.exists(traj_csv):
        t_df = pd.read_csv(traj_csv)
        present_methods = list(dict.fromkeys(str(m) for m in t_df["method"])) if len(t_df) > 0 and "method" in t_df.columns else []
        for method in present_methods:
            p3d = plot_3d_multi_uav_trajectories(
                traj_csv,
                os.path.join(traj_dir, f"trajectories_3d_{method}.png"),
                method=method,
                strict=True,
                save_pdf=save_pdf,
            )
            if p3d:
                generated.append(p3d)
            p2d = plot_2d_topdown_and_clearance(
                traj_csv,
                os.path.join(archive_dir, f"trajectories_2d_clearance_{method}.png"),
                method=method,
                strict=True,
                save_pdf=save_pdf,
            )
            if p2d:
                generated.append(p2d)
        if len(present_methods) >= 2:
            p_grid = plot_multi_algorithm_3d_comparison(
                traj_csv,
                os.path.join(traj_dir, "multi_algorithm_3d_comparison.png"),
                methods=present_methods,
                save_pdf=save_pdf,
            )
            if p_grid:
                generated.append(p_grid)
            p_coop = plot_cooperative_interaction_timelines(
                traj_csv,
                os.path.join(traj_dir, "cooperative_interaction_timelines.png"),
                methods=present_methods,
                save_pdf=save_pdf,
            )
            if p_coop:
                generated.append(p_coop)
            if "scenario_mode" in t_df.columns and "episode_seed" in t_df.columns:
                seen_modes = set()
                for _, row_m in t_df[["scenario_mode", "episode_seed"]].drop_duplicates().iterrows():
                    sc_m = str(row_m["scenario_mode"])
                    if sc_m in ("crossing", "opposing", "bottleneck", "swap", "merging", "obstacle_constrained") and sc_m not in seen_modes:
                        seen_modes.add(sc_m)
                        pm = plot_cooperative_interaction_timelines(
                            traj_csv,
                            os.path.join(traj_dir, f"cooperative_interaction_{sc_m}.png"),
                            methods=present_methods,
                            episode_seed=int(row_m["episode_seed"]),
                            save_pdf=save_pdf,
                        )
                        if pm:
                            generated.append(pm)

    print(f"[Plotter] Generated {len(generated)} CSV-derived figures (primary={primary_dir}, trajectories={traj_dir}, archive={archive_dir}):")
    for g in generated:
        print(f"  - {g}")
    return generated


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate Navigation-Only Figures from Real CSV Outputs")
    p.add_argument("--results_dir", type=str, default="results/nav_only")
    p.add_argument("--pdf", action="store_true", help="Also export vector PDF copies alongside PNGs")
    return p.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    generate_all(args.results_dir, save_pdf=bool(args.pdf))
