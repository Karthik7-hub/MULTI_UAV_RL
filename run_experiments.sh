#!/usr/bin/env sh
set -eu

EPISODES="${1:-1000}"
TOTAL_STEPS="${2:-0}"
EVAL_EPISODES="${3:-20}"
SEEDS="${4:-42 101 202}"
DEVICE="${5:-auto}"
OUT_DIR="${6:-results/nav_only}"
NUM_ENVS="${7:-4}"
FLEET_SIZES="${8:-4 8 12}"

if [ "$NUM_ENVS" -gt 1 ]; then
    VEC_BACKEND="subproc"
else
    VEC_BACKEND="sync"
fi

STEP_ARG=""
if [ "$TOTAL_STEPS" -gt 0 ]; then
    STEP_ARG="--total_env_steps $TOTAL_STEPS"
    BUDGET_DESC="${TOTAL_STEPS} steps (max_eps=${EPISODES})"
else
    BUDGET_DESC="exact ${EPISODES} completed episodes"
fi

PY="python3"
if [ -x ".venv/bin/python" ]; then
    PY=".venv/bin/python"
fi

echo "=== 1. Running Test Suite ==="
"$PY" -m pytest -v

for N_UAVS in $FLEET_SIZES; do
    if [ "$N_UAVS" -eq 4 ]; then
        UAV_SUFFIX=""
        EVAL_DIR="$OUT_DIR"
    else
        UAV_SUFFIX="_n${N_UAVS}"
        EVAL_DIR="${OUT_DIR}/fleet_n${N_UAVS}"
    fi

    CKPTS_HPA=""
    CKPTS_ASTAR=""
    CKPTS_PURE=""
    CKPTS_IPPO=""
    CKPTS_CPPO=""
    CKPTS_MADDPG=""

    for SEED in $SEEDS; do
        echo "=== 2. Training All 6 RL Models (N=${N_UAVS} UAVs, seed=${SEED}, budget=${BUDGET_DESC}, num_envs=${NUM_ENVS}) ==="
        # shellcheck disable=SC2086
        "$PY" train.py --algo mappo --policy hpa_residual --preset benchmark --num_uavs "$N_UAVS" --episodes "$EPISODES" $STEP_ARG --num_envs "$NUM_ENVS" --vec_backend "$VEC_BACKEND" --rollout_steps 160 --seed "$SEED" --output_dir "$OUT_DIR" --device "$DEVICE"
        # shellcheck disable=SC2086
        "$PY" train.py --algo mappo --policy astar_residual --preset benchmark --num_uavs "$N_UAVS" --episodes "$EPISODES" $STEP_ARG --num_envs "$NUM_ENVS" --vec_backend "$VEC_BACKEND" --rollout_steps 160 --seed "$SEED" --output_dir "$OUT_DIR" --device "$DEVICE"
        # shellcheck disable=SC2086
        "$PY" train.py --algo mappo --policy pure --preset benchmark --num_uavs "$N_UAVS" --episodes "$EPISODES" $STEP_ARG --num_envs "$NUM_ENVS" --vec_backend "$VEC_BACKEND" --rollout_steps 160 --seed "$SEED" --output_dir "$OUT_DIR" --device "$DEVICE"
        # shellcheck disable=SC2086
        "$PY" train.py --algo ippo --policy pure --preset benchmark --num_uavs "$N_UAVS" --episodes "$EPISODES" $STEP_ARG --num_envs "$NUM_ENVS" --vec_backend "$VEC_BACKEND" --rollout_steps 160 --seed "$SEED" --output_dir "$OUT_DIR" --device "$DEVICE"
        # shellcheck disable=SC2086
        "$PY" train.py --algo cppo --policy pure --preset benchmark --num_uavs "$N_UAVS" --episodes "$EPISODES" $STEP_ARG --num_envs "$NUM_ENVS" --vec_backend "$VEC_BACKEND" --rollout_steps 160 --seed "$SEED" --output_dir "$OUT_DIR" --device "$DEVICE"
        # shellcheck disable=SC2086
        "$PY" train.py --algo maddpg --policy pure --preset benchmark --num_uavs "$N_UAVS" --episodes "$EPISODES" $STEP_ARG --num_envs "$NUM_ENVS" --vec_backend "$VEC_BACKEND" --rollout_steps 160 --seed "$SEED" --output_dir "$OUT_DIR" --device "$DEVICE"

        CKPTS_HPA="$CKPTS_HPA $OUT_DIR/checkpoints/mappo_hpa_residual_benchmark${UAV_SUFFIX}_s${SEED}/best_model.pt"
        CKPTS_ASTAR="$CKPTS_ASTAR $OUT_DIR/checkpoints/mappo_astar_residual_benchmark${UAV_SUFFIX}_s${SEED}/best_model.pt"
        CKPTS_PURE="$CKPTS_PURE $OUT_DIR/checkpoints/mappo_pure_benchmark${UAV_SUFFIX}_s${SEED}/best_model.pt"
        CKPTS_IPPO="$CKPTS_IPPO $OUT_DIR/checkpoints/ippo_pure_benchmark${UAV_SUFFIX}_s${SEED}/best_model.pt"
        CKPTS_CPPO="$CKPTS_CPPO $OUT_DIR/checkpoints/cppo_pure_benchmark${UAV_SUFFIX}_s${SEED}/best_model.pt"
        CKPTS_MADDPG="$CKPTS_MADDPG $OUT_DIR/checkpoints/maddpg_pure_benchmark${UAV_SUFFIX}_s${SEED}/best_model.pt"
    done

    echo "=== 3. Multi-Seed All-Method Publication Evaluation (N=${N_UAVS} UAVs, ${EVAL_EPISODES} scenarios/seed) ==="
    # shellcheck disable=SC2086
    "$PY" evaluate.py --methods astar hpa astar_orca rrt_star sapf mappo_pure ippo maddpg cppo astar_mappo hpa_mappo \
        --preset benchmark --scenario_mode diverse --num_uavs "$N_UAVS" --num_episodes "$EVAL_EPISODES" \
        --publication_strict --cache_mode isolated_amortized \
        --ckpt_hpa_mappo $CKPTS_HPA --ckpt_astar_mappo $CKPTS_ASTAR --ckpt_mappo_pure $CKPTS_PURE \
        --ckpt_ippo $CKPTS_IPPO --ckpt_cppo $CKPTS_CPPO --ckpt_maddpg $CKPTS_MADDPG \
        --output_dir "$EVAL_DIR" --device "$DEVICE"

    if [ "$N_UAVS" -eq 4 ]; then
        echo "=== 4. Full Scenario, Scalability, Ablation & Primary/Archive Plot Suite (N=4) ==="
        # shellcheck disable=SC2086
        "$PY" run_navigation_experiments.py \
            --all_suites \
            --ablation_scenario_mode crossing \
            --presets benchmark metropolis chokepoint canyon maze spheres heldout_archipelago heldout_gauntlet \
            --methods astar hpa astar_orca rrt_star sapf mappo_pure ippo maddpg cppo astar_mappo hpa_mappo \
            --scenario_mode diverse --num_episodes "$EVAL_EPISODES" \
            --publication_strict --cache_mode isolated_amortized \
            --ckpt_hpa_mappo $CKPTS_HPA --ckpt_astar_mappo $CKPTS_ASTAR --ckpt_mappo_pure $CKPTS_PURE \
            --ckpt_ippo $CKPTS_IPPO --ckpt_cppo $CKPTS_CPPO --ckpt_maddpg $CKPTS_MADDPG \
            --output_dir "$OUT_DIR" --device "$DEVICE" --generate_plots --pdf
    fi
done
