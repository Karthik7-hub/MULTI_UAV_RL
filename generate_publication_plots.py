"""Navigation-Only Publication Figure Generator (Strictly Derived from Real CSV Data).

Reads saved training logs (`<results_dir>/logs/*_training.csv`), multi-seed benchmark
summaries (`<results_dir>/benchmarks/benchmark_summary.csv`), multi-scenario results,
and raw trajectory traces (`benchmark_trajectories.csv`) without fabricating or
hardcoding any metrics.
"""

import argparse
import glob
import os
from typing import Dict, List, Optional

from env.aerodynamics import AerodynamicsModel
from plots import (
    plot_2d_topdown_and_clearance,
    plot_3d_multi_uav_trajectories,
    plot_aerodynamic_power_curve,
    plot_multi_method_benchmark,
    plot_multi_scenario_comparison,
    plot_reward_decomposition,
    plot_training_convergence,
)


def generate_all(results_dir: str = "results/nav_only") -> List[str]:
    fig_dir = os.path.join(results_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    generated: List[str] = []

    # 1. Exact analytical aerodynamic power curve
    p_aero = plot_aerodynamic_power_curve(
        AerodynamicsModel(), os.path.join(fig_dir, "aerodynamic_power_curve.png")
    )
    generated.append(p_aero)

    # 2. All available training CSV curves in <results_dir>/logs
    train_csvs = sorted(glob.glob(os.path.join(results_dir, "logs", "*_training.csv")))
    if train_csvs:
        csv_map: Dict[str, str] = {}
        for path in train_csvs:
            tag = os.path.basename(path).replace("_training.csv", "")
            csv_map[tag] = path
        out_conv = plot_training_convergence(
            csv_map, os.path.join(fig_dir, "training_convergence_curves.png")
        )
        if out_conv:
            generated.append(out_conv)
        out_rew = plot_reward_decomposition(
            train_csvs[0], os.path.join(fig_dir, "reward_decomposition.png")
        )
        if out_rew:
            generated.append(out_rew)

    # 3. Multi-method benchmark summary
    sum_csv = os.path.join(results_dir, "benchmarks", "benchmark_summary.csv")
    if os.path.exists(sum_csv):
        out_b = plot_multi_method_benchmark(
            sum_csv, os.path.join(fig_dir, "multi_method_benchmark.png")
        )
        if out_b:
            generated.append(out_b)

    # 4. Multi-scenario comparison summary
    multi_csv = os.path.join(results_dir, "multi_scenario_summary.csv")
    if os.path.exists(multi_csv):
        out_m = plot_multi_scenario_comparison(
            multi_csv, os.path.join(fig_dir, "multi_scenario_comparison.png")
        )
        if out_m:
            generated.append(out_m)

    # 5. Raw logged 3D & 2D multi-UAV trajectory figures
    traj_csv = os.path.join(results_dir, "benchmarks", "benchmark_trajectories.csv")
    if os.path.exists(traj_csv):
        for method in ("hpa", "astar", "hpa_mappo"):
            p3d = plot_3d_multi_uav_trajectories(
                traj_csv,
                os.path.join(fig_dir, f"trajectories_3d_{method}.png"),
                method=method,
            )
            if p3d:
                generated.append(p3d)
            p2d = plot_2d_topdown_and_clearance(
                traj_csv,
                os.path.join(fig_dir, f"trajectories_2d_clearance_{method}.png"),
                method=method,
            )
            if p2d:
                generated.append(p2d)

    print(f"[Plotter] Generated {len(generated)} CSV-derived figures inside {fig_dir}:")
    for g in generated:
        print(f"  - {g}")
    return generated


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate Navigation-Only Figures from Real CSV Outputs")
    p.add_argument("--results_dir", type=str, default="results/nav_only")
    return p.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    generate_all(args.results_dir)
