# Multi-UAV Navigation Experiment Runner Guide

All experiments operate exclusively in the **navigation-only** architecture (`results/nav_only/...`) so legacy MEC outputs in `results/` remain untouched for archival auditing.

---

## 1. Environment Check

```bash
python main.py info
pytest -v
```

---

## 2. Progressive Verification Ladder (Recommended Before Large Runs)

Verify basic learning convergence on empty / simple worlds before training full-curriculum models:

```bash
# Step A: 1-UAV Empty Airspace Sanity Check (~25s CPU)
python train.py --algo mappo --policy pure --preset empty --num_uavs 1 --allow_single_uav_diagnostic --episodes 100 --actor_lr 5e-4 --no-curriculum --scenario_mode obstacle_free --reward_profile minimal --seed 42 --output_dir results/nav_only_diag

# Step B: 4-UAV Empty Multi-Agent Sanity Check (~80s CPU)
python train.py --algo mappo --policy pure --preset empty --num_uavs 4 --episodes 120 --actor_lr 5e-4 --no-curriculum --scenario_mode obstacle_free --reward_profile minimal --seed 42 --output_dir results/nav_only_diag

# Step C: 4-UAV IPPO Sanity Check
python train.py --algo ippo --policy pure --preset empty --num_uavs 4 --episodes 120 --actor_lr 5e-4 --no-curriculum --scenario_mode obstacle_free --reward_profile minimal --seed 42 --output_dir results/nav_only_diag
```

---

## 3. Multi-Budget Curriculum Training Commands (`100` to `20000` Episodes)

- `--curriculum` runs the 6-stage obstacle & encounter ladder (`obstacle_free` -> `single_obstacle` -> `four_obstacles` -> `corridor/opposing/bottleneck` -> `eight_obstacles` -> `twenty_and_unseen`) gated by validation success rates.
- Start with `--reward_profile minimal`; optionally switch to `--reward_profile shaped` for multi-objective proximity, intervention, smoothness, and propulsion energy penalties.

```bash
# Quick Smoke (10 episodes)
python train.py --algo mappo --policy hpa_residual --episodes 10 --val_interval 5 --val_episodes 4 --seed 42 --device cpu

# Standard Run (1,000 episodes across all 6 RL/hybrid models for N ∈ {4, 8, 12} UAVs)
for N_UAVS in 4 8 12; do
  python train.py --algo mappo --policy hpa_residual --num_uavs $N_UAVS --episodes 1000 --num_envs 4 --vec_backend subproc --rollout_steps 160 --seed 42 --device auto
  python train.py --algo mappo --policy astar_residual --num_uavs $N_UAVS --episodes 1000 --num_envs 4 --vec_backend subproc --rollout_steps 160 --seed 42 --device auto
  python train.py --algo mappo --policy pure --num_uavs $N_UAVS --episodes 1000 --num_envs 4 --vec_backend subproc --rollout_steps 160 --seed 42 --device auto
  python train.py --algo ippo --policy pure --num_uavs $N_UAVS --episodes 1000 --num_envs 4 --vec_backend subproc --rollout_steps 160 --seed 42 --device auto
  python train.py --algo cppo --policy pure --num_uavs $N_UAVS --episodes 1000 --num_envs 4 --vec_backend subproc --rollout_steps 160 --seed 42 --device auto
  python train.py --algo maddpg --policy pure --num_uavs $N_UAVS --episodes 1000 --num_envs 4 --vec_backend subproc --rollout_steps 160 --seed 42 --device auto
done

# Extended Multi-Seed Budgets (5,000 / 10,000 / 20,000 episodes — recommended on CUDA GPU)
python train.py --algo mappo --policy hpa_residual --episodes 5000 --critic_hidden_dim 256 --normalize_values --seed 42 --device auto
python train.py --algo mappo --policy hpa_residual --episodes 10000 --critic_hidden_dim 256 --normalize_values --seed 42 --device auto
python train.py --algo mappo --policy hpa_residual --episodes 20000 --critic_hidden_dim 256 --normalize_values --seed 42 --device auto
```

---

## 4. Fair Benchmark Evaluation & Zero-Residual Ablations

Missing RL checkpoints are rejected by default in `evaluate.py`.

```bash
# Classical + Cooperative Planners
python evaluate.py --methods astar hpa astar_orca --preset benchmark --num_episodes 20 --output_dir results/nav_only

# Controlled Zero-Residual Verification (w_res=0.0 vs w_res=1.0)
python evaluate.py --methods hpa hpa_mappo --preset benchmark --residual_weight 0.0 --ckpt_hpa_mappo <PATH_TO_BEST_MODEL_PT> --output_dir results/nav_only_ablation0
python evaluate.py --methods hpa hpa_mappo --preset benchmark --residual_weight 1.0 --ckpt_hpa_mappo <PATH_TO_BEST_MODEL_PT> --output_dir results/nav_only_ablation1

# Full 11-Method Publication Comparison (per fleet size N ∈ {4, 8, 12}, strict cache isolation)
python evaluate.py --preset benchmark --num_uavs 4 --num_episodes 20 --publication_strict --cache_mode isolated_amortized \
  --methods astar hpa astar_orca rrt_star sapf mappo_pure ippo maddpg cppo astar_mappo hpa_mappo \
  --ckpt_ippo results/nav_only/checkpoints/ippo_pure_benchmark_s42/best_model.pt \
  --ckpt_cppo results/nav_only/checkpoints/cppo_pure_benchmark_s42/best_model.pt \
  --ckpt_maddpg results/nav_only/checkpoints/maddpg_pure_benchmark_s42/best_model.pt \
  --ckpt_mappo_pure results/nav_only/checkpoints/mappo_pure_benchmark_s42/best_model.pt \
  --ckpt_astar_mappo results/nav_only/checkpoints/mappo_astar_residual_benchmark_s42/best_model.pt \
  --ckpt_hpa_mappo results/nav_only/checkpoints/mappo_hpa_residual_benchmark_s42/best_model.pt \
  --output_dir results/nav_only
```

---

## 5. Multi-Scenario Suite, Plotting & WebGL Simulator

```bash
python run_navigation_experiments.py --presets benchmark metropolis chokepoint canyon maze spheres --num_episodes 5 --output_dir results/nav_only
python generate_publication_plots.py --results_dir results/nav_only
python main.py sim --port 5000
```
