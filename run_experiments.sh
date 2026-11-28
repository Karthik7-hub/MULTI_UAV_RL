#!/usr/bin/env sh
set -eu

EPISODES="${1:-1000}"
EVAL_EPISODES="${2:-20}"
SEED="${3:-42}"
DEVICE="${4:-auto}"
OUT_DIR="${5:-results/nav_only}"

PY="python3"
if [ -x ".venv/bin/python" ]; then
    PY=".venv/bin/python"
fi

echo "=== 1. Running Test Suite ==="
"$PY" -m pytest -v

echo "=== 2. Training Primary Navigation Models (${EPISODES} episodes) ==="
"$PY" train.py --algo mappo --policy hpa_residual --preset benchmark --episodes "$EPISODES" --seed "$SEED" --output_dir "$OUT_DIR" --device "$DEVICE"
"$PY" train.py --algo mappo --policy pure --preset benchmark --episodes "$EPISODES" --seed "$SEED" --output_dir "$OUT_DIR" --device "$DEVICE"
"$PY" train.py --algo ippo --policy pure --preset benchmark --episodes "$EPISODES" --seed "$SEED" --output_dir "$OUT_DIR" --device "$DEVICE"

echo "=== 3. Fair 6-Method Evaluation (${EVAL_EPISODES} held-out seeds) ==="
"$PY" evaluate.py --preset benchmark --num_episodes "$EVAL_EPISODES" \
    --ckpt_hpa_mappo "$OUT_DIR/checkpoints/mappo_hpa_residual_benchmark_s${SEED}/best_model.pt" \
    --ckpt_mappo_pure "$OUT_DIR/checkpoints/mappo_pure_benchmark_s${SEED}/best_model.pt" \
    --ckpt_ippo "$OUT_DIR/checkpoints/ippo_pure_benchmark_s${SEED}/best_model.pt" \
    --output_dir "$OUT_DIR" --device "$DEVICE"

echo "=== 4. Multi-Scenario Scaling & Fresh CSV Plotting ==="
"$PY" run_navigation_experiments.py --presets benchmark metropolis chokepoint canyon maze spheres --num_episodes 5 --output_dir "$OUT_DIR" --device "$DEVICE"
"$PY" generate_publication_plots.py --results_dir "$OUT_DIR"
