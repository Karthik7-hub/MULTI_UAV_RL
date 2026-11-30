"""Standalone Navigation-Only Figure Regenerator."""

import argparse
from generate_publication_plots import generate_all


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Regenerate Navigation-Only Figures from CSV Logs")
    p.add_argument("--results_dir", type=str, default="results/nav_only")
    p.add_argument("--pdf", action="store_true")
    args = p.parse_args()
    generate_all(args.results_dir, save_pdf=bool(args.pdf))
