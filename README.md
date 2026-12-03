# Multi-UAV 3D Navigation with Portal-Based HPA* and MAPPO

A navigation-only 3D multi-UAV path planning, cooperative navigation, and collision avoidance research framework built on **3D Portal-Based Hierarchical A* (HPA*)** and **Multi-Agent Proximal Policy Optimization (MAPPO)** under **Centralized Training and Decentralized Execution (CTDE)**.

All Mobile Edge Computing (MEC), task-offloading actors, task queues, wireless channel contention models, and MEC rewards have been completely removed from the active pipeline so experiments evaluate pure 3D multi-UAV navigation honestly and reproducibly.

---

## Standardized 4-UAV Physics & Observation Specification

| Component | Standardized Parameter |
|---|---|
| Airspace Bounds | `200 × 200 × 100 m` (`[0,200] × [0,200] × [0,100]`) |
| Primary Fleet | `num_uavs = 4` simultaneous UAVs (plus explicit Stage-1 `1-UAV` diagnostic flag) |
| Maximum Airspeed (`v_max`) | `5.0 m/s` |
| Maximum Acceleration (`a_max`) | `2.0 m/s^2` |
| Timestep (`delta_t`) | `0.5 s` (`episode_length = 160` steps = `80.0 s`) |
| Goal Arrival Tolerance (`reach_tolerance`) | `2.0 m` (absorbing freeze on arrival: `stop_on_arrival = True`) |
| Minimum Inter-UAV Separation (`d_safe`) | `5.0 m` |
| Physical Obstacle Margin (`obstacle_margin`) | `2.0 m` (`spawn_margin = 4.5 m`) |
| Local Receptive Field (`sensing_radius`) | `25.0 m` (strictly masked outside 25 m; true 3D finite-height geometry) |
| Action Space | Normalized continuous 3D movement command in `[-1.0, 1.0]^3` |
| Observation Dimensions (4 UAVs) | `57`-dim Pure RL (zero planner leakage) · `72`-dim HPA*/A*-guided |
| Centralized Critic State (4 UAVs) | `137`-dim Pure RL · `197`-dim HPA*/A*-guided |
| Portal HPA* Defaults | `region_size = 25.0 m`, `voxel_resolution = 5.0 m` |

---

## Hierarchical Architecture & Control Pipeline

```mermaid
flowchart LR
    Map["3D Obstacles (Finite Cylinders & Spheres)"] --> HPA["Portal-Based 3D HPA* (25m Regions / 5m Voxels)"]
    HPA -->|"Global Polylines + Cached Graph"| PP["3D Pure Pursuit Reference Controller"]
    Obs["Local 25m 3D Sensing + Peers + Goal Unit Dir"] --> Actor["Shared Decentralized MAPPO Actor"]
    PP -->|"Normalized Ref Action (a_ref)"| Combine["Terminal-Damped Residual Mixing"]
    Actor -->|"Bounded Residual (w_res * damp * a_res)"| Combine
    Combine -->|"a_comb -> a_max=2 m/s^2, v_max=5 m/s"| SF["Continuous 3D SafetyFilter + Final Collision Verifier"]
    SF --> Env["Synchronized 4-UAV Kinematics & Propulsion Energy"]
    Env -->|"Complete Global State (137/197d)"| Critic["Centralized Critic (Train Only)"]
```

---

## Primary 6 Comparison Methods (+ Extended Suite)

1. **`astar`**: Flat 3D A* (`AStar3DPlanner`) + 3D Pure Pursuit
2. **`hpa`**: Canonical Portal-Based 3D HPA* (`HierarchicalAStar`) + 3D Pure Pursuit
3. **`astar_orca`**: 3D A* + ORCA Cooperative Reciprocal Velocity Avoidance (`AStarORCABaseline`)
4. **`ippo`**: Independent PPO (DTDE, true per-agent local values & advantages with active arrival masking)
5. **`mappo_pure`**: Pure MAPPO (CTDE, 57-dim local sensing only, zero planner leakage)
6. **`hpa_mappo`**: Proposed Portal 3D HPA* + Pure Pursuit + MAPPO Residual (`72`-dim local + path context)

Extended baselines also available via `--methods`: `rrt_star`, `sapf`, `maddpg`, `cppo`, `astar_mappo`.

---

## Quick Start & Reproducible Commands

```powershell
# 1. Inspect hardware / CPU / PyTorch environment
python main.py info

# 2. Run test suite
pytest -v

# 3. Sanity learning verification: Stage 1 (1-UAV Empty) & Stage 2 (4-UAV Empty)
python train.py --algo mappo --policy pure --preset empty --num_uavs 1 --allow_single_uav_diagnostic --episodes 100 --no-curriculum --scenario_mode obstacle_free --reward_profile minimal --seed 42 --output_dir results/nav_only
python train.py --algo mappo --policy pure --preset empty --num_uavs 4 --episodes 120 --no-curriculum --scenario_mode obstacle_free --reward_profile minimal --seed 42 --output_dir results/nav_only

# 4. Full curriculum training across ALL 6 RL models & fleet sizes N ∈ {4, 8, 12} (default: 1000 episodes x 3 seeds)
#    Linux / macOS one-shot script:
sh run_experiments.sh
#    Windows PowerShell one-shot script:
.\run_experiments.ps1

#    Manual single-seed / single-fleet examples (pass --num_uavs 4, 8, or 12; N=8/12 auto-suffix _n8/_n12):
python train.py --algo mappo --policy hpa_residual --num_uavs 4 --episodes 1000 --num_envs 4 --vec_backend subproc --rollout_steps 160 --seed 42 --output_dir results/nav_only --device auto
python train.py --algo mappo --policy astar_residual --num_uavs 4 --episodes 1000 --num_envs 4 --vec_backend subproc --rollout_steps 160 --seed 42 --output_dir results/nav_only --device auto
python train.py --algo mappo --policy pure --num_uavs 4 --episodes 1000 --num_envs 4 --vec_backend subproc --rollout_steps 160 --seed 42 --output_dir results/nav_only --device auto
python train.py --algo ippo --policy pure --num_uavs 4 --episodes 1000 --num_envs 4 --vec_backend subproc --rollout_steps 160 --seed 42 --output_dir results/nav_only --device auto
python train.py --algo cppo --policy pure --num_uavs 4 --episodes 1000 --num_envs 4 --vec_backend subproc --rollout_steps 160 --seed 42 --output_dir results/nav_only --device auto
python train.py --algo maddpg --policy pure --num_uavs 4 --episodes 1000 --num_envs 4 --vec_backend subproc --rollout_steps 160 --seed 42 --output_dir results/nav_only --device auto

# 5. Fair Publication Evaluation (strict cache isolation, strict feasibility, strict kinematic success, missing checkpoints rejected)
python evaluate.py --methods astar hpa astar_orca --preset benchmark --num_episodes 20 --cache_mode isolated_amortized --output_dir results/nav_only
python evaluate.py --preset benchmark --num_episodes 20 --publication_strict --cache_mode isolated_amortized --ckpt_ippo results/nav_only/checkpoints/ippo_pure_benchmark_s42/best_model.pt --ckpt_mappo_pure results/nav_only/checkpoints/mappo_pure_benchmark_s42/best_model.pt --ckpt_hpa_mappo results/nav_only/checkpoints/mappo_hpa_residual_benchmark_s42/best_model.pt --output_dir results/nav_only

# 6. Multi-Scenario Classical + HPA* Comparison & Fresh CSV Plots
python run_navigation_experiments.py --presets benchmark metropolis chokepoint canyon maze spheres --num_episodes 5 --output_dir results/nav_only
python generate_publication_plots.py --results_dir results/nav_only

# 7. Launch Synchronized 4-UAV WebGL Simulator (AeroPlan 3D)
python main.py sim --port 5000
```

See [docs/NAVIGATION_AUDIT_AND_ARCHITECTURE.md](docs/NAVIGATION_AUDIT_AND_ARCHITECTURE.md), [RUN_EXPERIMENT.md](RUN_EXPERIMENT.md), and [RUN_ON_MAC.md](RUN_ON_MAC.md) for detailed guides and audit disclosures.
