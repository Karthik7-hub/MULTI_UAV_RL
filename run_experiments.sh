#!/usr/bin/env sh
set -eu

EPISODES="${1:-1000}"
TOTAL_STEPS="${2:-120000}"
EVAL_EPISODES="${3:-20}"
SEEDS="${4:-42 101 202}"
DEVICE="${5:-auto}"
OUT_DIR="${6:-results/nav_only}"

PY="python3"
if [ -x ".venv/bin/python" ]; then
    PY=".venv/bin/python"
fi

echo "=== 1. Running Test Suite ==="
"$PY" -m pytest -v

PRIMARY_SEED=""
for SEED in $SEEDS; do
    if [ -z "$PRIMARY_SEED" ]; then
        PRIMARY_SEED="$SEED"
    fi
    echo "=== 2. Training All Navigation MARL Variants (seed=${SEED}, budget=${TOTAL_STEPS} steps) ==="
    "$PY" train.py --algo mappo --policy hpa_residual --preset benchmark --episodes "$EPISODES" --total_env_steps "$TOTAL_STEPS" --seed "$SEED" --output_dir "$OUT_DIR" --device "$DEVICE"
    "$PY" train.py --algo mappo --policy astar_residual --preset benchmark --episodes "$EPISODES" --total_env_steps "$TOTAL_STEPS" --seed "$SEED" --output_dir "$OUT_DIR" --device "$DEVICE"
    "$PY" train.py --algo mappo --policy pure --preset benchmark --episodes "$EPISODES" --total_env_steps "$TOTAL_STEPS" --seed "$SEED" --output_dir "$OUT_DIR" --device "$DEVICE"
    "$PY" train.py --algo ippo --policy pure --preset benchmark --episodes "$EPISODES" --total_env_steps "$TOTAL_STEPS" --seed "$SEED" --output_dir "$OUT_DIR" --device "$DEVICE"
    "$PY" train.py --algo cppo --policy pure --preset benchmark --episodes "$EPISODES" --total_env_steps "$TOTAL_STEPS" --seed "$SEED" --output_dir "$OUT_DIR" --device "$DEVICE"
    "$PY" train.py --algo maddpg --policy pure --preset benchmark --episodes "$EPISODES" --total_env_steps "$TOTAL_STEPS" --seed "$SEED" --output_dir "$OUT_DIR" --device "$DEVICE"
done

CKPT_HPA="$OUT_DIR/checkpoints/mappo_hpa_residual_benchmark_s${PRIMARY_SEED}/best_model.pt"
CKPT_ASTAR="$OUT_DIR/checkpoints/mappo_astar_residual_benchmark_s${PRIMARY_SEED}/best_model.pt"
CKPT_PURE="$OUT_DIR/checkpoints/mappo_pure_benchmark_s${PRIMARY_SEED}/best_model.pt"
CKPT_IPPO="$OUT_DIR/checkpoints/ippo_pure_benchmark_s${PRIMARY_SEED}/best_model.pt"
CKPT_CPPO="$OUT_DIR/checkpoints/cppo_pure_benchmark_s${PRIMARY_SEED}/best_model.pt"
CKPT_MADDPG="$OUT_DIR/checkpoints/maddpg_pure_benchmark_s${PRIMARY_SEED}/best_model.pt"

echo "=== 3. Fair Multi-Method Evaluation (${EVAL_EPISODES} diverse scenarios) ==="
"$PY" evaluate.py --methods astar hpa astar_orca rrt_star sapf mappo_pure ippo maddpg cppo astar_mappo hpa_mappo \
    --preset benchmark --scenario_mode diverse --num_episodes "$EVAL_EPISODES" \
    --ckpt_hpa_mappo "$CKPT_HPA" --ckpt_astar_mappo "$CKPT_ASTAR" --ckpt_mappo_pure "$CKPT_PURE" \
    --ckpt_ippo "$CKPT_IPPO" --ckpt_cppo "$CKPT_CPPO" --ckpt_maddpg "$CKPT_MADDPG" \
    --output_dir "$OUT_DIR" --device "$DEVICE"

echo "=== 4. Multi-Scenario Scaling & Fresh CSV Plotting ==="
"$PY" run_navigation_experiments.py \
    --presets benchmark metropolis chokepoint canyon maze spheres heldout_archipelago heldout_gauntlet \
    --methods astar hpa astar_orca mappo_pure ippo maddpg cppo astar_mappo hpa_mappo \
    --scenario_mode diverse --num_episodes 6 \
    --ckpt_hpa_mappo "$CKPT_HPA" --ckpt_astar_mappo "$CKPT_ASTAR" --ckpt_mappo_pure "$CKPT_PURE" \
    --ckpt_ippo "$CKPT_IPPO" --ckpt_cppo "$CKPT_CPPO" --ckpt_maddpg "$CKPT_MADDPG" \
    --output_dir "$OUT_DIR" --device "$DEVICE" --generate_plots --pdf
