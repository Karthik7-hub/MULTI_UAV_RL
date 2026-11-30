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
from typing import Dict, List, Optional
import pandas as pd

from config import UAVPhysicsConfig
from env.aerodynamics import AerodynamicsModel
from plots import (
    plot_2d_topdown_and_clearance,
    plot_3d_multi_uav_trajectories,
    plot_aerodynamic_power_curve,
    plot_multi_algorithm_3d_comparison,
    plot_multi_method_benchmark,
    plot_multi_scenario_comparison,
    plot_multi_seed_convergence,
    plot_pareto_navigation_fronts,
    plot_reward_decomposition,
    plot_training_convergence,
)


def generate_all(results_dir: str = "results/nav_only", save_pdf: bool = False) -> List[str]:
    fig_dir = os.path.join(results_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    generated: List[str] = []

    # 1. Exact analytical aerodynamic power curve aligned with standardized v_max=5.0 m/s
    v_max_std = float(UAVPhysicsConfig().v_max)
    p_aero = plot_aerodynamic_power_curve(
        AerodynamicsModel(v_max=v_max_std),
        os.path.join(fig_dir, "aerodynamic_power_curve.png"),
        save_pdf=save_pdf,
    )
    generated.append(p_aero)

    # 2. All available training CSV curves in <results_dir>/logs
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
                os.path.join(fig_dir, f"reward_decomposition_{tag}.png"),
                save_pdf=save_pdf,
            )
            if out_rew:
                generated.append(out_rew)
        out_conv = plot_training_convergence(
            csv_map, os.path.join(fig_dir, "training_convergence_curves.png"), save_pdf=save_pdf
        )
        if out_conv:
            generated.append(out_conv)
        out_ms_conv = plot_multi_seed_convergence(
            seed_groups, os.path.join(fig_dir, "multi_seed_convergence.png"), save_pdf=save_pdf
        )
        if out_ms_conv:
            generated.append(out_ms_conv)

    # 3. Multi-method benchmark summary & Pareto fronts
    sum_csv = os.path.join(results_dir, "benchmarks", "benchmark_summary.csv")
    if os.path.exists(sum_csv):
        out_b = plot_multi_method_benchmark(
            sum_csv, os.path.join(fig_dir, "multi_method_benchmark.png"), save_pdf=save_pdf
        )
        if out_b:
            generated.append(out_b)
        out_par = plot_pareto_navigation_fronts(
            sum_csv, os.path.join(fig_dir, "pareto_navigation_fronts.png"), save_pdf=save_pdf
        )
        if out_par:
            generated.append(out_par)

    # 4. Multi-scenario comparison summary
    multi_csv = os.path.join(results_dir, "multi_scenario_summary.csv")
    if os.path.exists(multi_csv):
        out_m = plot_multi_scenario_comparison(
            multi_csv, os.path.join(fig_dir, "multi_scenario_comparison.png"), save_pdf=save_pdf
        )
        if out_m:
            generated.append(out_m)

    # 5. Raw logged 3D & 2D multi-UAV trajectory figures (STRICTLY ONLY for methods present in CSV)
    traj_csv = os.path.join(results_dir, "benchmarks", "benchmark_trajectories.csv")
    if os.path.exists(traj_csv):
        t_df = pd.read_csv(traj_csv)
        present_methods = list(dict.fromkeys(str(m) for m in t_df["method"])) if len(t_df) > 0 and "method" in t_df.columns else []
        for method in present_methods:
            p3d = plot_3d_multi_uav_trajectories(
                traj_csv,
                os.path.join(fig_dir, f"trajectories_3d_{method}.png"),
                method=method,
                strict=True,
                save_pdf=save_pdf,
            )
            if p3d:
                generated.append(p3d)
            p2d = plot_2d_topdown_and_clearance(
                traj_csv,
                os.path.join(fig_dir, f"trajectories_2d_clearance_{method}.png"),
                method=method,
                strict=True,
                save_pdf=save_pdf,
            )
            if p2d:
                generated.append(p2d)
        if len(present_methods) >= 2:
            p_grid = plot_multi_algorithm_3d_comparison(
                traj_csv,
                os.path.join(fig_dir, "multi_algorithm_3d_comparison.png"),
                methods=present_methods,
                save_pdf=save_pdf,
            )
            if p_grid:
                generated.append(p_grid)

    print(f"[Plotter] Generated {len(generated)} CSV-derived figures inside {fig_dir}:")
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
