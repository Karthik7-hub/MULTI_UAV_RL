"""Clean Evaluator for Navigation-Only HPA*/A* + Pure Pursuit + MAPPO Ablation."""

import argparse
from typing import List, Optional

from evaluate import parse_args as eval_parse_args
from evaluate import run_benchmark


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Evaluate HPA*/A* + MAPPO Navigation Checkpoints vs Baselines")
    p.add_argument("--preset", default="benchmark")
    p.add_argument("--planner", choices=["hpa", "astar"], default="hpa")
    p.add_argument("--ckpt", type=str, default=None, help="Path to trained nav_only MAPPO checkpoint")
    p.add_argument("--num_episodes", type=int, default=8)
    p.add_argument("--base_seed", type=int, default=90000)
    p.add_argument("--output_dir", type=str, default="results/nav_only")
    p.add_argument("--allow_untrained_smoke", action="store_true")
    p.add_argument("--device", type=str, default="auto")
    args = p.parse_args(argv)

    hybrid_method = "hpa_mappo" if args.planner == "hpa" else "astar_mappo"
    methods = [args.planner, hybrid_method]
    eval_argv = [
        "--methods", *methods,
        "--preset", args.preset,
        "--num_episodes", str(args.num_episodes),
        "--base_seed", str(args.base_seed),
        "--output_dir", args.output_dir,
        "--device", args.device,
    ]
    if args.ckpt:
        flag = "--ckpt_hpa_mappo" if hybrid_method == "hpa_mappo" else "--ckpt_astar_mappo"
        eval_argv.extend([flag, args.ckpt])
    elif args.allow_untrained_smoke:
        eval_argv.append("--allow_untrained_smoke")

    run_benchmark(eval_parse_args(eval_argv))


if __name__ == "__main__":
    main()
