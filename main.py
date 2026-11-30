"""Unified CLI Dispatcher for Navigation-Only Multi-UAV HPA* + MAPPO Research."""

import argparse
import sys

from utils.device import DeviceManager


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-UAV 3D Hierarchical A* (HPA*) + MAPPO Navigation Research CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py info
  python main.py train --algo mappo --policy hpa_residual --episodes 1000 --seed 42
  python main.py train --algo mappo --policy pure --episodes 1000 --seed 42
  python main.py eval --methods astar hpa astar_orca --preset benchmark --num_episodes 10
  python main.py plot --results_dir results/nav_only --pdf
  python main.py sim --port 5000
        """,
    )
    parser.add_argument(
        "command",
        choices=["info", "train", "eval", "plot", "sim"],
        help="Subcommand to execute",
    )
    args, rest = parser.parse_known_args()

    if args.command == "info":
        dev = DeviceManager.select_device("auto")
        DeviceManager.print_diagnostics(dev)
    elif args.command == "train":
        from train import parse_args as train_parse_args
        from train import train

        train(train_parse_args(rest))
    elif args.command == "eval":
        from evaluate import parse_args as eval_parse_args
        from evaluate import run_benchmark

        run_benchmark(eval_parse_args(rest))
    elif args.command == "plot":
        from generate_publication_plots import generate_all
        from generate_publication_plots import parse_args as plot_parse_args

        p_args = plot_parse_args(rest)
        generate_all(p_args.results_dir, save_pdf=bool(p_args.pdf))
    elif args.command == "sim":
        sim_p = argparse.ArgumentParser(prog="main.py sim")
        sim_p.add_argument("--host", default="127.0.0.1")
        sim_p.add_argument("--port", type=int, default=5000)
        sim_p.add_argument("--debug", action="store_true")
        s_args = sim_p.parse_args(rest)
        from simulator_server import run_server

        run_server(host=s_args.host, port=s_args.port, debug=s_args.debug)


if __name__ == "__main__":
    main()
