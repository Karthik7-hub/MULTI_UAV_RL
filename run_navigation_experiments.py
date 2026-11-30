"""Multi-Scenario Navigation Suite: Classical Planners & HPA* + MAPPO Ablations.

Evaluates 3D Portal HPA*, Flat 3D A*, 3D RRT*, 3D SAPF (and optional trained
MAPPO / HPA*+MAPPO checkpoints) across diverse airspace presets (`benchmark`,
`metropolis`, `chokepoint`, `canyon`, `maze`, `spheres`) and multi-UAV scenarios,
logging planning expansions, caching speedups, fallback rates, and safety metrics.
"""

import argparse
import csv
import os
from typing import Any, Dict, List, Optional

from config import ENV_PRESETS
from evaluate import parse_args as eval_parse_args
from evaluate import run_benchmark


DEFAULT_PRESETS = ["benchmark", "metropolis", "chokepoint", "canyon", "maze", "spheres"]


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
        if args.ckpt_hpa_mappo:
            eval_argv.extend(["--ckpt_hpa_mappo", args.ckpt_hpa_mappo])
        if args.ckpt_astar_mappo:
            eval_argv.extend(["--ckpt_astar_mappo", args.ckpt_astar_mappo])
        if args.ckpt_mappo_pure:
            eval_argv.extend(["--ckpt_mappo_pure", args.ckpt_mappo_pure])
        if args.ckpt_ippo:
            eval_argv.extend(["--ckpt_ippo", args.ckpt_ippo])
        if args.ckpt_maddpg:
            eval_argv.extend(["--ckpt_maddpg", args.ckpt_maddpg])
        if args.ckpt_cppo:
            eval_argv.extend(["--ckpt_cppo", args.ckpt_cppo])
        if args.allow_untrained_smoke:
            eval_argv.append("--allow_untrained_smoke")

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
    if getattr(args, "generate_plots", False):
        from generate_publication_plots import generate_all

        generate_all(args.output_dir, save_pdf=bool(getattr(args, "pdf", False)))
    return agg_csv


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-Scenario Navigation Experiments")
    p.add_argument("--presets", nargs="+", choices=list(ENV_PRESETS.keys()), default=DEFAULT_PRESETS)
    p.add_argument("--methods", nargs="+", default=["astar", "hpa", "astar_orca"])
    p.add_argument("--scenario_mode", type=str, default="diverse")
    p.add_argument("--num_episodes", type=int, default=6)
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
    p.add_argument("--ckpt_hpa_mappo", type=str, default=None)
    p.add_argument("--ckpt_astar_mappo", type=str, default=None)
    p.add_argument("--ckpt_mappo_pure", type=str, default=None)
    p.add_argument("--ckpt_ippo", type=str, default=None)
    p.add_argument("--ckpt_maddpg", type=str, default=None)
    p.add_argument("--ckpt_cppo", type=str, default=None)
    p.add_argument("--allow_untrained_smoke", action="store_true")
    p.add_argument("--generate_plots", action="store_true")
    p.add_argument("--pdf", action="store_true")
    p.add_argument("--output_dir", type=str, default="results/nav_only")
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args(argv)


if __name__ == "__main__":
    run_experiments(parse_args())
