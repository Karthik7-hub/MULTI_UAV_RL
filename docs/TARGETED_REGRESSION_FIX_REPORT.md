# Targeted Regression Fix & Scientific Integrity Report (`feature/multi-uav-navigation-only`)

This report documents the targeted remediation passes implemented on branch `feature/multi-uav-navigation-only` in response to [`docs/COMPREHENSIVE_REGRESSION_AUDIT.md`](COMPREHENSIVE_REGRESSION_AUDIT.md) and the independent audit findings. All existing navigation-only architectural improvements (complete MEC/offloading removal, `5.0 m/s` & `0.5 s` kinematics, canonical 3D HPA*, 57/72-dim navigation observations, strict `nav_only_v1` checkpoints, and 4-UAV fleet defaults) are preserved.

---

## 1. Summary of Implemented Fixes by Module

### P0 — Scientific Integrity, Evaluation, Manifests & Plotting
- **No Silent Algorithm Substitution in Plotting (`plots/render_publication_figures.py`, `generate_publication_plots.py`):**
  - Removed the silent fallback that substituted `df["method"].iloc[0]` when a requested method was missing from `benchmark_trajectories.csv`.
  - `plot_3d_multi_uav_trajectories` and `plot_2d_topdown_and_clearance` now raise `ValueError` under `strict=True` or return `None` without writing any file under `strict=False`.
  - `generate_publication_plots.py` iterates strictly over `present_methods` actually recorded in CSV telemetry, uses `AerodynamicsModel(v_max=5.0)`, generates multi-algorithm 3D comparisons (`plot_multi_algorithm_3d_comparison`), Pareto navigation fronts (`plot_pareto_navigation_fronts`), and multi-seed convergence curves (`plot_multi_seed_convergence`) when multi-seed CSVs exist, and supports `--pdf` export.
- **Recorded Environment Metadata & `2.0 m` Plotting Tolerance (`plots/render_publication_figures.py`, `evaluate.py`):**
  - `evaluate.py` writes `benchmark_trajectories_meta.json` capturing actual episode `bounds`, `obstacles`, `starts`, `goals`, and `reach_tolerance` per episode.
  - Plotters load recorded episode geometry from `benchmark_trajectories_meta.json`, `benchmark_manifest.json`, or CSV columns rather than reconstructing default preset geometry, and default `reach_tolerance` to metadata / `2.0 m` (instead of legacy `5.0 m`).
- **Diverse Shared Evaluation Manifest & Wilson Confidence Intervals (`evaluate.py`):**
  - `generate_scenario_manifest()` defaults to `--scenario_mode diverse`, generating distinct feasibility-verified cooperative/randomized missions (`default`, `crossing`, `corridor`, `opposing`, `bottleneck`, `random_clutter`, etc.) saved in `scenario_manifest.json` and shared identically across every evaluated algorithm.
  - Replaced `0%` CI reporting at `100%` / `n=1` binomial success with Wilson binomial 95% intervals (`_wilson_ci_pct`) and report `NaN` std/CI when `n < 2` (`_mean_std_ci`).
  - Added provenance logging (`git_commit`, `checkpoint_sha256`, `train_seed`, `train_env_steps`, `test_env_interactions`, `cache_source`) to `benchmark_manifest.json` and summary outputs.
- **Held-Out Map Separation (`config.py`, `env/multi_uav_env.py`, `train.py`):**
  - Removed `"unseen"` from `CURRICULUM_STAGES` Stage 6 and `_target_val_modes()` in `train.py`.
  - Added held-out evaluation presets (`"heldout_archipelago"`, `"heldout_gauntlet"`) and ensured held-out generation uses disjoint obstacle/layout pools from `"random_clutter"`.

### P1 — MARL Correctness, Checkpointing & Resume Continuity
- **MAPPO / IPPO / CPPO Value Denormalization (`models/mappo.py`, `models/ippo.py`, `models/cppo.py`):**
  - Fixed `get_value` / `get_values` / `get_values_batch` to scale critic network predictions by `_value_scale()` (`return_rms.std`) when `normalize_values=True`.
  - Added per-agent absorption cutoffs (`active_masks`), optional `bounded_gaussian` / LayerNorm, and consistent metadata storage/checks (`action_scale`, `sensing_radius`, `planner_type`, `region_size`, `voxel_resolution`, `v_max`, `delta_t`, `d_safe`, `reach_tolerance`).
- **MADDPG Truncation Bootstrapping (`models/maddpg.py`):**
  - Fixed Bellman target calculation to use `(1.0 - term_t)` instead of `(1.0 - done_t)` so horizon truncations properly bootstrap `gamma * Q_target(s', pi_target(o'))`.
  - Extended `ReplayBuffer.add_batch` / `select_actions_batch` for multi-env training alongside `critic_hidden_dim` and optimizer/meta checkpoint checks.
- **Training Resume & Vectorized Offsets (`train.py`, `env/vec_env.py`):**
  - Added `--resume_from` state persistence/reload preserving `episode`, `total_env_steps`, `curr_stage_idx`, `stage_episodes`, `best_score`, optimizers, RNG states, CSV append continuity, and monotonic `ep_offset` across vectorized envs (`SyncVectorNavEnv`, `SubprocVectorNavEnv`).
  - Enabled `num_envs > 1` collection for `cppo` and `maddpg`, fixed `early_stopped` termination, and synced CLI `--batch_size 128`.

### P1 — Physics, Geometry, Planners & Safety Filter
- **Post-Filter Kinematic Verification & Regularization (`env/safety_filter.py`):**
  - Updated `SafetyFilter.filter_trajectories` to run `_project_velocity_kinematic` / `_segment_safe_for_uav` across all active UAVs when `v_max` / `a_max` are specified (not only when obstacle/peer conflict intervened), while still allowing emergency braking > `a_max` when required for safety and recording `acceleration_limit_violations` & `emergency_braking_events`.
  - Separated physical collisions (`d_seg < physical_peer_diam` / `d_obs < 0`) from safety-margin violations (`d_seg < d_safe` / `d_obs < obstacle_margin`) and tracked per-UAV interventions (`per_uav_interventions`) and `collided_uav_ids`.
- **Geometry & Circular Import Fix (`env/geometry.py`, `env/vec_env.py`):**
  - Fixed 5-tuple sphere parsing in `parse_obstacle`, added `obstacle_outward_normal_3d`, fixed empty/degenerate `nearest_and_sensed_obstacles_3d`, and added AABB broadphase + conditional cylinder check in `segment_min_obstacle_clearance_3d`.
  - Removed top-level circular import (`from models.apf import SAPFNavigator`) in `env/vec_env.py` so `models.*` can be imported cleanly in any order.
- **SAPF Near-Goal Zeno Fix & ORCA Overlap (`models/apf.py`, `models/orca.py`):**
  - Replaced `(d_goal - 2.0) / 10.0` in `SAPFNavigator.compute_force` (which vanished at `d_goal = 2.0 m`, causing an asymptotic stall right outside `reach_tolerance = 2.0 m`) with `np.clip(d_goal / 5.0, 0.25, 1.0)`.
  - Updated `AStarORCABaseline` / `ORCANavigator` to use `obstacle_outward_normal_3d`, outward normal recovery on peer overlap, and `a_max` fallback velocity clamping.
- **Reward Sharing, Visibility, Curriculum Ratio & Tight-Margin Transparency (`env/multi_uav_env.py`, `env/astar_guided_env.py`, `models/astar.py`, `models/hpa.py`, `models/rrt_star.py`):**
  - Synced `env.collided_uavs` from continuous swept `collided_uav_ids` and kept physically flying peers visible when `terminate_on_collision=False`.
  - Wired `curriculum_ratio` obstacle difficulty scaling and aligned `reward_sharing` (`matched_team` vs `individual`).
  - Propagated `used_tight_margin` (`d_safe=0` fallback) into `used_fallback` and `planning_tight_margin_fallbacks`.

### P1 — AeroPlan 3D Simulator Restoration & Backend Fixes
- **Backend Fixes (`simulator/flight_engine.py`, `simulator_server.py`):**
  - Fixed per-UAV `safety_intervened` to use `per_uav_interventions.get(j, False)` instead of broadcasting the fleet intervention count to every UAV.
  - Replaced `0`/`0.0` error/inapplicable placeholders with `None` (`N/A` in UI) for missing checkpoints and unavailable vectors (`reference_vector`, `learned_correction_vector`, `weighted_correction_vector`).
  - Added real per-step normalized observation vectors (`target_rel`, `vel_rel`, `obs_rel`), planner explanation (`g_cost`, `h_cost`, `f_cost`, `direction_chosen`, `explored_nodes_count`), `cold_start_prep_ms`, `cached_query_time_ms`, `cache_source`, `physical_collisions`, `safety_margin_violations`, `/api/random_endpoints`, `/api/model_status`, and full-trajectory `/api/compare` with per-planner `checkpoint_paths`.
- **Frontend Workstation Restoration (`simulator/static/index.html`, `simulator/static/js/app.js`, `simulator/static/css/style.css`):**
  - Restored the 3-column AeroPlan 3D interface: top navigation bar with `Top`/`Side`/`3D` camera buttons and `Benchmark` modal trigger; left `World Configuration` panel with airspace bounds, HPA* parameters, 3D structural layer toggles, per-UAV (`U0–U3`) endpoints + `Randomize`, and Obstacle Catalog CRUD (`+ Cylinder`, `+ Sphere`, enable/disable, inline dimension editing, delete); right `Decision Inspector` panel with UAV switcher tabs, 2x2 telemetry, unit observation/action breakdown, safety filter status, decision explanation subviews, 11-algorithm `Active Trajectory Layers` overlay toggles with trained/missing checkpoint badges, and comparative telemetry cards; bottom synchronized playback bar with checkpoint selection and `Compare All`.

### P2 — CLI Entrypoints, Archival Doc Banners & Test Coverage
- **CLI Entrypoints (`main.py`, `run_navigation_experiments.py`, `run_experiments.ps1`, `run_experiments.sh`):**
  - Restored `main.py plot`, RL baseline checkpoint arguments (`--ckpt_ippo`, `--ckpt_maddpg`, `--ckpt_cppo`, `--residual_mode`, `--residual_max_ratio`, `--scenario_mode diverse`), and multi-seed experiment runner scripts.
- **Quarantined Obsolete Documentation:**
  - Added archival warning banners to 17 legacy MEC / stale-claim markdown files (`docs/*.md`, `research_paper/README.md`, `research_paper/manuscript/research_paper.md`, `research_paper/evidence/*.md`, `research_paper/supplementary/*.md`).
- **Regression Test Suites (`tests/test_framework.py`, `tests/test_obstacle_circumnavigation.py`, `tests/test_research_integrity.py`):**
  - Restored non-MEC regression tests across classical planners, MARL updates, checkpoint roundtrip, GAE truncation bootstrapping, continuous swept peer swaps, station holding, kinematic limits, ORCA head-on symmetry breaking, finite cylinder/sphere geometry, and SAPF detour arrival.
  - Added P0/P1 integrity tests covering plotter non-substitution, recorded environment metadata & `2.0 m` tolerance, diverse manifest + Wilson CIs, held-out preset disjointness, value denormalization, MADDPG truncation targets, strict checkpoint metadata rejection, `reward_sharing` & `curriculum_ratio`, tight-margin fallback flags, `--resume_from` state continuity, and Flask `/api/compare` + `N/A` honesty.

---

## 2. Verification Results (Observed After Final Code Edits)

- **Full Unit & Integration Suite (`.\.venv\Scripts\python.exe -m pytest -v`):**
  - **59 passed, 0 failed** (1 pytest cache file warning) across all 12 test files in `69.05 s`.
- **Frontend & API Static/Integration Checks:**
  - `node --check simulator/static/js/app.js`: exited `0` (zero syntax errors).
  - DOM/JS ID cross-check: `116` HTML IDs, `107` `getElementById` references, `Missing: []`.
  - Flask `test_client()` verified `/`, `/api/presets`, `/api/model_status`, `/api/random_endpoints`, `/api/plan`, and `/api/compare`.
- **CLI Benchmark + Publication Plot Smoke Check (`evaluate.py` + `main.py plot --pdf`):**
  - Ran `hpa`, `astar`, and `sapf` over `2` diverse `benchmark` episodes (all 3 reached `100.0%` fleet arrival with `0.00` collisions) and generated `20` PNG/PDF figures in temporary verification output (`aerodynamic_power_curve`, `multi_algorithm_3d_comparison`, `multi_method_benchmark`, `pareto_navigation_fronts`, `trajectories_2d_clearance_*`, `trajectories_3d_*`).
- **Performance Profiler (`.\.venv\Scripts\python.exe profile_training.py --steps 160 --output results/nav_only/profile_report.json`):**
  - `20`-obstacle `metropolis`: `hpa_cold_start_ms = 1176.74 ms`, `hpa_disk_hit_ms = 74.79 ms`, `hpa_ram_hit_ms = 1.47 ms`, `hpa_cached_query_ms = 0.007 ms`, `astar_cold_grid_prep_ms = 1.46 ms`, `astar_query_ms = 0.02 ms`.
  - Per-step latency (`AStarGuidedEnv` + `MAPPOAgent`): `physics_and_safety_ms = 0.991 ms`, `obs_build_ms = 0.104 ms`, `critic_state_build_ms = 0.061 ms`, `actor_infer_ms = 0.556 ms`, `critic_infer_ms = 0.215 ms`.
  - Throughput (`empty`, 160–640 steps): `mappo/pure` `166.6 env_steps/s` (`666.3 samples/s`, `sync`, `thr=1`); `mappo/hpa_residual` `67.3 env_steps/s` (`subproc`, `E=4`, `thr=1`) vs `48.8 env_steps/s` (`sync`, `E=1`, `thr=4`).

---

## 3. Remaining Unresolved Items & Limitations

1. **Live Chrome DevTools Interactive Browser Inspection Skipped (Blocked):**
   - Attempting to connect the `chrome_devtools` MCP browser agent to inspect rendered WebGL frames and interactive clicks live on `http://127.0.0.1:5000` failed because Google Chrome remote debugging was not active on this machine (`DevToolsActivePort` ENOENT). Static JS syntax (`node --check`), DOM binding checks, and Flask `test_client()` checks passed; interactive WebGL visual verification in Chrome remains to be executed with remote debugging enabled.
2. **Full Multi-Seed RL Training & Publication Benchmarking Not Yet Re-Run:**
   - Per task scope constraints, full multi-seed RL training (`1,000+` episodes across `mappo_pure`, `hpa_mappo`, `astar_mappo`, `ippo`, `maddpg`, `cppo`) and full-scale held-out benchmarks have not been executed yet; no new comparative RL empirical claims are warranted until `run_experiments.ps1` / `run_experiments.sh` and `evaluate.py` are run with trained `nav_only_v1` checkpoints across seeds.
3. **Working Tree Includes Pre-Existing Untracked Manuscript Build Artifacts:**
   - Untracked files such as `existingworks/`, `requirements-lock.txt`, `research_paper/manuscript/research_paper.{aux,bbl,blg,fdb_latexmk,fls,out,pdf}`, and `research_paper/overleaf_bundle*` exist locally on disk and were left untouched outside targeted regression commits unless explicitly selected.
