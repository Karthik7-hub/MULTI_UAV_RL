# Complete Execution Guide (macOS · Windows · Linux)

Reproducible navigation-only execution across macOS (Apple Silicon MPS or CPU), Windows, and Linux.

---

## One-Shot Scripts

- **Windows (PowerShell)**: `.\run_experiments.ps1`
- **macOS / Linux (Shell)**: `sh run_experiments.sh` (or `caffeinate -dimsu sh run_experiments.sh` on macOS)

> **Device Note:** For compact 4-UAV MLPs (`obs_dim=57..72`), `--device auto` runs reliably on CPU on both macOS and Windows without host-GPU transfer overhead. Use CUDA (`--device auto`) when scaling to long 5,000–20,000 episode multi-seed runs.

---

## Manual Step-by-Step Pipeline

```bash
# 1. Verify environment & run tests
python3 main.py info
pytest -v

# 2. Verify Stage 1 (1-UAV) and Stage 2 (4-UAV) empty-airspace learning
python3 train.py --algo mappo --policy pure --preset empty --num_uavs 1 --allow_single_uav_diagnostic --episodes 100 --actor_lr 5e-4 --no-curriculum --scenario_mode obstacle_free --reward_profile minimal --seed 42 --output_dir results/nav_only
python3 train.py --algo mappo --policy pure --preset empty --num_uavs 4 --episodes 120 --actor_lr 5e-4 --no-curriculum --scenario_mode obstacle_free --reward_profile minimal --seed 42 --output_dir results/nav_only

# 3. Train competing 4-UAV navigation models (example 1000 episodes)
python3 train.py --algo mappo --policy hpa_residual --episodes 1000 --seed 42 --output_dir results/nav_only --device auto
python3 train.py --algo mappo --policy pure --episodes 1000 --seed 42 --output_dir results/nav_only --device auto
python3 train.py --algo ippo --policy pure --episodes 1000 --seed 42 --output_dir results/nav_only --device auto

# 4. Run 6-method fair benchmark (requires all trained checkpoints)
python3 evaluate.py --preset benchmark --num_episodes 20 \
  --ckpt_ippo results/nav_only/checkpoints/ippo_pure_benchmark_s42/best_model.pt \
  --ckpt_mappo_pure results/nav_only/checkpoints/mappo_pure_benchmark_s42/best_model.pt \
  --ckpt_hpa_mappo results/nav_only/checkpoints/mappo_hpa_residual_benchmark_s42/best_model.pt \
  --output_dir results/nav_only --device auto

# 5. Multi-scenario scaling & fresh CSV figures
python3 run_navigation_experiments.py --presets benchmark metropolis chokepoint canyon maze spheres --num_episodes 5 --output_dir results/nav_only
python3 generate_publication_plots.py --results_dir results/nav_only

# 6. Launch Synchronized 4-UAV 3D Web Simulator
python3 main.py sim --port 5000
```
