# Navigation-Only Scientific Integrity Audit & Architecture Report

## 1. Status of Historical `main` / Branch Results (Invalidated / Quarantined)

All historical MEC/offloading logs, checkpoints, and tables stored under `results/` on `main` (`6b289c3`) and prior experimental branches (`fix/astar-mappo-navigation`, `fix/research-integrity-and-simulation`) are preserved untouched for audit traceability, **NOT** overwritten, and **invalidated** as evidence for the navigation-only claims:

- **Previous MEC Coupling**: `main` trained a dual-head movement + offloading actor (`OBS_DIM=22`, `state_dim=52`) with task queues, wireless OFDMA delays, and unbalanced MEC rewards. Legacy checkpoints under `results/checkpoints/*.pt` are strictly rejected by `IncompatibleCheckpointError`.
- **Previous "HPA*" Claim on `main`**: Flat 26-connected voxel A* followed by Pure Pursuit was mislabeled as Hierarchical A*. It lacked region partitioning, portal abstractions, and hierarchical search.
- **Dimension Mismatch in `fix/astar-mappo-navigation`**: Declared `state_dim = 180` while actually producing `192` global state features (`tests/test_astar_guided.py` failed prior to rebuild).
- **Curriculum Spawn Defect**: Shrinking nominal start ring radii from `65 m` down to `20 m` crossed directly over buildings located at `r = 42.5 m`, while randomized offsets lacked consistent validation.
- **Simulator Integrity Defects on `main`**: Single-UAV-only visualizer initialized models with `obs_dim=20, state_dim=40` against `22/52` checkpoints (silently falling back to random weights), hardcoded `residual_weight=0.0`, substituted `mappo_pure` for hybrid A*+MAPPO, displayed `PATH_FOUND` as green success, and rendered unexecuted spline approximations by default.
- **Safety Filter Sphere & Non-Absorbing Arrival Defects**: Entering a sphere from outside returned `t_entry=0.0` (causing boundary push instead of ray-entry clamping), and arrived agents within `5 m` could still move outside goal tolerance (`deadband=0.5 m`).

---

## 2. Verified Architectural Fixes on `feature/multi-uav-navigation-only`

1. **Complete MEC Removal**: Removed `env/comms_compute.py`, `plots/plot_mec_curves.py`, offloading heads, task queues, edge server positions, wireless communication models, and MEC rewards.
2. **Canonical Portal-Based 3D HPA* (`models/hpa.py`)**: Partitioned airspace into cubic regions (default `25 m`, `5 m` fine voxels), extracted multi-entrance connected-component boundary portals, cached reusable static region-portal graphs, searched abstract portal graphs via A*, refined segments with fine local A* + continuous validation, recorded abstract vs fine expansions separately, returned `None` on unreachable goals, and tracked explicit flat-A* fallback flags.
3. **Standardized 4-UAV Navigation Physics (`env/multi_uav_env.py`, `env/geometry.py`, `env/safety_filter.py`)**:
   - `200 × 200 × 100 m` airspace, `v_max = 5.0 m/s`, `a_max = 2.0 m/s^2`, `delta_t = 0.5 s`, `reach_tolerance = 2.0 m`, `d_safe = 5.0 m`, `sensing_radius = 25.0 m`.
   - Normalized continuous `[-1, 1]^3` movement actions with enforced acceleration limits and absorbing goal locking (`stop_on_arrival=True`).
   - Shared true 3D continuous geometry (`env/geometry.py`) supporting finite-height cylinders and 3D spheres without sphere entry tunneling, plus independent post-filter continuous verification (`verify_final_positions`).
   - Eliminated curriculum start-radius contraction through obstacles; enforced post-spawn obstacle and pairwise separation validation across all 12 scenario modes.
4. **Observation Scale & Zero Leakage (`env/observation_builder.py`)**:
   - Pure RL (`obs_dim=57`, `state_dim=137` for 4 UAVs) receives ZERO planner paths or waypoints and masks obstacles/peers strictly beyond `25.0 m` in true 3D.
   - HPA*/A*-guided (`obs_dim=72`, `state_dim=197` for 4 UAVs) receives lookahead waypoints, path deviation, progress, and normalized reference action.
   - Added unit goal direction `goal_dir_unit` and fine close-range distance `near_dist` to eliminate vanishing relative vectors near `reach_tolerance = 2.0 m`.
5. **MARL Integrity & ORCA Cooperative Baseline (`models/mappo.py`, `models/ippo.py`, `models/orca.py`, `evaluate.py`)**:
   - Multi-episode `RolloutBuffer` with exact per-episode GAE boundaries, truncation bootstrapping, and active-agent arrival masking.
   - Fixed IPPO to use independent `(T, N)` local values, rewards, and advantages without cross-agent averaging.
   - Added `AStarORCABaseline` (3D A* + ORCA reciprocal half-plane velocity projection) alongside `astar`, `hpa`, `ippo`, `mappo_pure`, `hpa_mappo`.
   - Enforced strict checkpoint rejection by default in `evaluate.py` and `FlightEngine` (`CHECKPOINT_NOT_LOADED` / `INCOMPATIBLE_CHECKPOINT`).
6. **Synchronized 4-UAV Simulator (`simulator/flight_engine.py`, `simulator_server.py`, `simulator/static/*`)**:
   - Executes simultaneous 4-UAV missions (plus explicit Stage-1 single-UAV diagnostic mode) using the exact training/benchmark pipeline, renders straight-segment executed trajectories by default (`Visualization-Only Spline` OFF), synchronizes world config/bounds/resolution, and displays HPA* regions, portals, 25 m sensing spheres, and reference/correction/executed vectors.
