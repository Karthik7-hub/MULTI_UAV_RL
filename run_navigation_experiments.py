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
            "--base_seed", str(args.base_seed),
            "--region_size", str(args.region_size),
            "--voxel_res", str(args.voxel_res),
            "--sensing_radius", str(args.sensing_radius),
            "--residual_weight", str(args.residual_weight),
            "--output_dir", sub_out,
            "--device", args.device,
        ]
        if args.ckpt_hpa_mappo:
            eval_argv.extend(["--ckpt_hpa_mappo", args.ckpt_hpa_mappo])
        if args.ckpt_astar_mappo:
            eval_argv.extend(["--ckpt_astar_mappo", args.ckpt_astar_mappo])
        if args.ckpt_mappo_pure:
            eval_argv.extend(["--ckpt_mappo_pure", args.ckpt_mappo_pure])
        if args.allow_untrained_smoke:
            eval_argv.append("--allow_untrained_smoke")

        _, sum_csv, _ = run_benchmark(eval_parse_args(eval_argv))
        if os.path.exists(sum_csv):
            with open(sum_csv, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    all_summaries.append(row)

    agg_csv = os.path.join(args.output_dir, "multi_scenario_summary.csv")
    if all_summaries:
        with open(agg_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(all_summaries[0].keys()))
            w.writeheader()
            w.writerows(all_summaries)
        print(f"[Experiments] Saved combined multi-scenario summary -> {agg_csv}")
    return agg_csv


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-Scenario Navigation Experiments")
    p.add_argument("--presets", nargs="+", choices=list(ENV_PRESETS.keys()), default=DEFAULT_PRESETS)
    p.add_argument("--methods", nargs="+", default=["astar", "hpa", "rrt_star", "sapf"])
    p.add_argument("--scenario_mode", type=str, default="default")
    p.add_argument("--num_episodes", type=int, default=4)
    p.add_argument("--base_seed", type=int, default=90000)
    p.add_argument("--region_size", type=float, default=25.0)
    p.add_argument("--voxel_res", type=float, default=5.0)
    p.add_argument("--sensing_radius", type=float, default=25.0)
    p.add_argument("--residual_weight", type=float, default=1.0)
    p.add_argument("--ckpt_hpa_mappo", type=str, default=None)
    p.add_argument("--ckpt_astar_mappo", type=str, default=None)
    p.add_argument("--ckpt_mappo_pure", type=str, default=None)
    p.add_argument("--allow_untrained_smoke", action="store_true")
    p.add_argument("--output_dir", type=str, default="results/nav_only")
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args(argv)


if __name__ == "__main__":
    run_experiments(parse_args())
