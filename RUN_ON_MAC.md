# Complete Execution Guide (Linux · macOS · Windows)

Reproducible navigation-only execution across Linux (workstation GPU/CPU), macOS (Apple Silicon), and Windows.

---

## Hardware & Device Notes

- **Linux Workstation (e.g., 128 GB RAM + Quadro P2000 `sm_61`)**: Always pass `--device auto` (NEVER hardcode `--device cuda`). `utils/device.py` probes kernel compatibility and automatically uses CUDA when the installed PyTorch build supports `sm_61` or falls back cleanly to CPU otherwise. Pair with `--num_envs 4` (or `8`) `--vec_backend subproc --rollout_steps 160` for high simulation throughput.
- **macOS (Apple Silicon M-series)**: `--device auto` selects Apple Silicon `mps` when `torch.backends.mps.is_available()`. For compact 4-UAV MLPs (`obs_dim=57..72`), you can compare `--device cpu` vs `--device auto` since small-batch CPU inference avoids MPS host-GPU synchronization overhead; always keep `--num_envs 4 --vec_backend subproc`.
- **Windows**: Use `--device auto` (or `cpu`) with `--num_envs 4 --vec_backend subproc --rollout_steps 160`.

---

## One-Shot Multi-Seed Scripts (Default: Exact 1000 Completed Episodes × 3 Seeds × Fleet Sizes N ∈ {4, 8, 12})

- **Linux / macOS (Shell)**: `sh run_experiments.sh` (or `caffeinate -dimsu sh run_experiments.sh` on macOS)
  - Optional positional args: `sh run_experiments.sh [EPISODES] [TOTAL_STEPS_OR_0] [EVAL_EPISODES] [SEEDS] [DEVICE] [OUT_DIR] [NUM_ENVS] [FLEET_SIZES]`
  - Default runs **`EPISODES=1000`**, `TOTAL_STEPS=0` (**exact 1,000 completed episodes** per seed, model, and fleet size), across **`FLEET_SIZES="4 8 12"`**, all **6 RL/hybrid models** (`hpa_residual`, `astar_residual`, `mappo pure`, `ippo pure`, `cppo pure`, `maddpg pure`), and all **11 publication-evaluated methods** (`--publication_strict --cache_mode isolated_amortized`).
  - Linux / macOS exact-1000-episode multi-fleet run: `sh run_experiments.sh 1000 0 20 "42 101 202" auto results/nav_only 4 "4 8 12"`
  - Single-fleet-size (4-UAV only) run: `sh run_experiments.sh 1000 0 20 "42 101 202" auto results/nav_only 4 "4"`
- **Windows (PowerShell)**: `.\run_experiments.ps1`
  - Example: `.\run_experiments.ps1 -Episodes 1000 -TotalEnvSteps 0 -EvalEpisodes 20 -Seeds @(42,101,202) -Device auto -NumEnvs 4 -FleetSizes @(4,8,12)`

> **Checkpoint Organization (`N=4, 8, 12`)**: Because observation and critic state dimensions depend on fleet size ($N$), `train.py` writes `N=4` to `<run>_s<seed>` and automatically suffixes `N=8` and `N=12` as `<run>_n8_s<seed>` and `<run>_n12_s<seed>` inside `results/nav_only/checkpoints/` so fleet sizes never overwrite one another and the WebGL simulator discovers all three cleanly.

---

## Manual Step-by-Step Pipeline

```bash
# 1. Verify environment & run tests
python3 main.py info
pytest -v

# 2. Verify Stage 1 (1-UAV) and Stage 2 (4-UAV) empty-airspace learning
python3 train.py --algo mappo --policy pure --preset empty --num_uavs 1 --allow_single_uav_diagnostic --episodes 100 --actor_lr 5e-4 --no-curriculum --scenario_mode obstacle_free --reward_profile minimal --seed 42 --output_dir results/nav_only
python3 train.py --algo mappo --policy pure --preset empty --num_uavs 4 --episodes 120 --actor_lr 5e-4 --no-curriculum --scenario_mode obstacle_free --reward_profile minimal --seed 42 --output_dir results/nav_only

# 3. Train ALL 6 competing navigation models across N ∈ {4, 8, 12} UAVs (exact 1000 completed episodes per seed)
for N_UAVS in 4 8 12; do
  UAV_SUFFIX=$([ "$N_UAVS" -eq 4 ] && echo "" || echo "_n${N_UAVS}")
  EVAL_DIR=$([ "$N_UAVS" -eq 4 ] && echo "results/nav_only" || echo "results/nav_only/fleet_n${N_UAVS}")
  for SEED in 42 101 202; do
    python3 train.py --algo mappo --policy hpa_residual --num_uavs "$N_UAVS" --episodes 1000 --num_envs 4 --vec_backend subproc --rollout_steps 160 --seed $SEED --output_dir results/nav_only --device auto
    python3 train.py --algo mappo --policy astar_residual --num_uavs "$N_UAVS" --episodes 1000 --num_envs 4 --vec_backend subproc --rollout_steps 160 --seed $SEED --output_dir results/nav_only --device auto
    python3 train.py --algo mappo --policy pure --num_uavs "$N_UAVS" --episodes 1000 --num_envs 4 --vec_backend subproc --rollout_steps 160 --seed $SEED --output_dir results/nav_only --device auto
    python3 train.py --algo ippo --policy pure --num_uavs "$N_UAVS" --episodes 1000 --num_envs 4 --vec_backend subproc --rollout_steps 160 --seed $SEED --output_dir results/nav_only --device auto
    python3 train.py --algo cppo --policy pure --num_uavs "$N_UAVS" --episodes 1000 --num_envs 4 --vec_backend subproc --rollout_steps 160 --seed $SEED --output_dir results/nav_only --device auto
    python3 train.py --algo maddpg --policy pure --num_uavs "$N_UAVS" --episodes 1000 --num_envs 4 --vec_backend subproc --rollout_steps 160 --seed $SEED --output_dir results/nav_only --device auto
  done

  # 4. Fair publication evaluation per fleet size N (enforces --publication_strict & --cache_mode isolated_amortized)
  python3 evaluate.py --preset benchmark --scenario_mode diverse --num_uavs "$N_UAVS" --num_episodes 20 \
    --publication_strict --cache_mode isolated_amortized \
    --methods astar hpa astar_orca rrt_star sapf mappo_pure ippo maddpg cppo astar_mappo hpa_mappo \
    --ckpt_hpa_mappo "results/nav_only/checkpoints/mappo_hpa_residual_benchmark${UAV_SUFFIX}_s42/best_model.pt" "results/nav_only/checkpoints/mappo_hpa_residual_benchmark${UAV_SUFFIX}_s101/best_model.pt" "results/nav_only/checkpoints/mappo_hpa_residual_benchmark${UAV_SUFFIX}_s202/best_model.pt" \
    --ckpt_astar_mappo "results/nav_only/checkpoints/mappo_astar_residual_benchmark${UAV_SUFFIX}_s42/best_model.pt" "results/nav_only/checkpoints/mappo_astar_residual_benchmark${UAV_SUFFIX}_s101/best_model.pt" "results/nav_only/checkpoints/mappo_astar_residual_benchmark${UAV_SUFFIX}_s202/best_model.pt" \
    --ckpt_mappo_pure "results/nav_only/checkpoints/mappo_pure_benchmark${UAV_SUFFIX}_s42/best_model.pt" "results/nav_only/checkpoints/mappo_pure_benchmark${UAV_SUFFIX}_s101/best_model.pt" "results/nav_only/checkpoints/mappo_pure_benchmark${UAV_SUFFIX}_s202/best_model.pt" \
    --ckpt_ippo "results/nav_only/checkpoints/ippo_pure_benchmark${UAV_SUFFIX}_s42/best_model.pt" "results/nav_only/checkpoints/ippo_pure_benchmark${UAV_SUFFIX}_s101/best_model.pt" "results/nav_only/checkpoints/ippo_pure_benchmark${UAV_SUFFIX}_s202/best_model.pt" \
    --ckpt_cppo "results/nav_only/checkpoints/cppo_pure_benchmark${UAV_SUFFIX}_s42/best_model.pt" "results/nav_only/checkpoints/cppo_pure_benchmark${UAV_SUFFIX}_s101/best_model.pt" "results/nav_only/checkpoints/cppo_pure_benchmark${UAV_SUFFIX}_s202/best_model.pt" \
    --ckpt_maddpg "results/nav_only/checkpoints/maddpg_pure_benchmark${UAV_SUFFIX}_s42/best_model.pt" "results/nav_only/checkpoints/maddpg_pure_benchmark${UAV_SUFFIX}_s101/best_model.pt" "results/nav_only/checkpoints/maddpg_pure_benchmark${UAV_SUFFIX}_s202/best_model.pt" \
    --output_dir "$EVAL_DIR" --device auto
done

# Optional: Compare pure cold-start vs 100% warm-cache planning on matched scenarios (4 UAVs)
python3 evaluate.py --preset benchmark --scenario_mode diverse --num_episodes 20 --cache_mode cold --publication_strict --methods hpa hpa_mappo --ckpt_hpa_mappo results/nav_only/checkpoints/mappo_hpa_residual_benchmark_s42/best_model.pt results/nav_only/checkpoints/mappo_hpa_residual_benchmark_s101/best_model.pt results/nav_only/checkpoints/mappo_hpa_residual_benchmark_s202/best_model.pt --output_dir results/nav_only/cache_cold --device auto
python3 evaluate.py --preset benchmark --scenario_mode diverse --num_episodes 20 --cache_mode warm --publication_strict --methods hpa hpa_mappo --ckpt_hpa_mappo results/nav_only/checkpoints/mappo_hpa_residual_benchmark_s42/best_model.pt results/nav_only/checkpoints/mappo_hpa_residual_benchmark_s101/best_model.pt results/nav_only/checkpoints/mappo_hpa_residual_benchmark_s202/best_model.pt --output_dir results/nav_only/cache_warm --device auto

# 5. Multi-scenario scaling, planning scalability, N-UAV scalability, crossing ablation & curated plots (4-UAV primary suite)
python3 run_navigation_experiments.py --all_suites --ablation_scenario_mode crossing --publication_strict --cache_mode isolated_amortized \
  --presets benchmark metropolis chokepoint canyon maze spheres heldout_archipelago heldout_gauntlet \
  --methods astar hpa astar_orca rrt_star sapf mappo_pure ippo maddpg cppo astar_mappo hpa_mappo \
  --num_episodes 20 \
  --ckpt_hpa_mappo results/nav_only/checkpoints/mappo_hpa_residual_benchmark_s42/best_model.pt results/nav_only/checkpoints/mappo_hpa_residual_benchmark_s101/best_model.pt results/nav_only/checkpoints/mappo_hpa_residual_benchmark_s202/best_model.pt \
  --ckpt_astar_mappo results/nav_only/checkpoints/mappo_astar_residual_benchmark_s42/best_model.pt results/nav_only/checkpoints/mappo_astar_residual_benchmark_s101/best_model.pt results/nav_only/checkpoints/mappo_astar_residual_benchmark_s202/best_model.pt \
  --ckpt_mappo_pure results/nav_only/checkpoints/mappo_pure_benchmark_s42/best_model.pt results/nav_only/checkpoints/mappo_pure_benchmark_s101/best_model.pt results/nav_only/checkpoints/mappo_pure_benchmark_s202/best_model.pt \
  --ckpt_ippo results/nav_only/checkpoints/ippo_pure_benchmark_s42/best_model.pt results/nav_only/checkpoints/ippo_pure_benchmark_s101/best_model.pt results/nav_only/checkpoints/ippo_pure_benchmark_s202/best_model.pt \
  --ckpt_cppo results/nav_only/checkpoints/cppo_pure_benchmark_s42/best_model.pt results/nav_only/checkpoints/cppo_pure_benchmark_s101/best_model.pt results/nav_only/checkpoints/cppo_pure_benchmark_s202/best_model.pt \
  --ckpt_maddpg results/nav_only/checkpoints/maddpg_pure_benchmark_s42/best_model.pt results/nav_only/checkpoints/maddpg_pure_benchmark_s101/best_model.pt results/nav_only/checkpoints/maddpg_pure_benchmark_s202/best_model.pt \
  --output_dir results/nav_only --device auto --generate_plots --pdf

# Outputs are organized into:
# - results/nav_only/figures/primary/       (8 primary figures: 01..08 in PNG + PDF)
# - results/nav_only/figures/trajectories/  (per-method 3D trajectories + comparison grid)
# - results/nav_only/figures/archive/       (full diagnostic suite: convergence, timings, Pareto, clearances)

# 6. Launch Synchronized 4-UAV 3D Web Simulator
python3 main.py sim --port 5000
```
