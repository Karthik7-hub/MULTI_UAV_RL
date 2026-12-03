"""Hierarchical Guided Multi-UAV Environment (HPA* / Flat A* + Pure Pursuit + MAPPO).

Navigation-only authoritative execution pipeline operating in standardized
normalized action space `[-1, 1]^3` with `v_max=5.0 m/s`, `a_max=2.0 m/s^2`,
`delta_t=0.5 s`, `reach_tolerance=2.0 m`, and `d_safe=5.0 m`.

Zero-duplicate optimization:
- Calls `MultiUAVEnv._reset_world()` and `MultiUAVEnv._step_physics()` directly so
  observations and centralized critic states are built ONCE per step/reset.
- Uses `PrecomputedPolyline` and single-pass `precomputed_path_devs` +
  `precomputed_obs_scans` caches across replanning, rewards, actor obs, and critic state.
"""

import math
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from config import MasterConfig
from env.multi_uav_env import MultiUAVEnv
from env.observation_builder import (
    PrecomputedPolyline,
    build_navigation_global_state,
    build_navigation_uav_obs,
    compute_path_deviation_and_remaining,
)
from models.astar import AStar3DPlanner, PurePursuit3DController
from models.hpa import HierarchicalAStar


def combine_guided_movement(
    ref_action: np.ndarray,
    raw_correction: np.ndarray,
    dist_to_goal: float,
    arrived: bool,
    path_valid: bool,
    reach_tolerance: float,
    decel_dist: float,
    residual_weight: float = 1.0,
    residual_max_ratio: float = 0.35,
    apply_terminal_damping: bool = True,
) -> Dict[str, Any]:
    """Combines normalized reference command with bounded MAPPO residual correction in [-1, 1]^3."""
    ref_arr = np.asarray(ref_action, dtype=np.float32)
    corr_raw = np.asarray(raw_correction, dtype=np.float32)
    max_corr = max(0.0, float(residual_max_ratio))

    corr_norm = float(np.linalg.norm(corr_raw))
    if corr_norm > max_corr and corr_norm > 1e-8:
        bounded_corr = (corr_raw * (max_corr / corr_norm)).astype(np.float32)
    else:
        bounded_corr = corr_raw.copy()

    if arrived or dist_to_goal <= reach_tolerance or not path_valid:
        zeros = np.zeros(3, dtype=np.float32)
        return {
            "reference_action": zeros,
            "raw_correction": corr_raw,
            "bounded_correction": zeros if (arrived or not path_valid) else bounded_corr,
            "weighted_correction": zeros,
            "combined_action": zeros,
            "damping": 0.0,
        }

    if apply_terminal_damping:
        damping = float(np.clip((dist_to_goal - reach_tolerance) / max(1e-4, decel_dist), 0.0, 1.0))
    else:
        damping = 1.0

    if float(residual_weight) == 0.0:
        weighted_corr = np.zeros(3, dtype=np.float32)
        combined = ref_arr.copy()
    else:
        weighted_corr = (float(residual_weight) * damping * bounded_corr).astype(np.float32)
        combined = (ref_arr + weighted_corr).astype(np.float32)

    comb_norm = float(np.linalg.norm(combined))
    if comb_norm > 1.0 and comb_norm > 1e-8:
        combined = (combined / comb_norm).astype(np.float32)

    return {
        "reference_action": ref_arr,
        "raw_correction": corr_raw,
        "bounded_correction": bounded_corr,
        "weighted_correction": weighted_corr,
        "combined_action": combined,
        "damping": damping,
    }


class AStarGuidedEnv(MultiUAVEnv):
    """Unified Multi-UAV Navigation Environment coupling HPA*/A*, Pure Pursuit, and MAPPO."""

    def __init__(
        self,
        cfg: Optional[MasterConfig] = None,
        residual_weight: Optional[float] = None,
        planner_type: Optional[str] = None,
        region_size: Optional[float] = None,
        voxel_resolution: Optional[float] = None,
        sensing_radius: Optional[float] = None,
        residual_max_ratio: Optional[float] = None,
        num_waypoints_k: Optional[int] = None,
        apply_terminal_damping: Optional[bool] = None,
        lightweight_telemetry: bool = False,
        build_state: bool = True,
        defer_initial_plan: bool = False,
    ):
        cfg = cfg or MasterConfig()
        if planner_type is not None:
            cfg.planner.planner_type = str(planner_type).lower()
        if region_size is not None:
            cfg.planner.region_size = float(region_size)
        if voxel_resolution is not None:
            cfg.planner.voxel_resolution = float(voxel_resolution)
        if num_waypoints_k is not None:
            cfg.planner.num_waypoints_k = int(num_waypoints_k)
        if sensing_radius is not None:
            cfg.perception.sensing_radius = float(sensing_radius)
        if residual_weight is not None:
            cfg.perception.residual_weight = float(residual_weight)
        if residual_max_ratio is not None:
            cfg.perception.residual_max_ratio = float(residual_max_ratio)
        if apply_terminal_damping is not None:
            cfg.perception.apply_terminal_damping = bool(apply_terminal_damping)

        self.planner_type = str(cfg.planner.planner_type).lower()
        self.region_size = float(cfg.planner.region_size)
        self.voxel_resolution = float(cfg.planner.voxel_resolution)
        self.sensing_radius = float(cfg.perception.sensing_radius)
        self.residual_weight = float(cfg.perception.residual_weight)
        self.residual_max_ratio = float(cfg.perception.residual_max_ratio)
        self.apply_terminal_damping = bool(cfg.perception.apply_terminal_damping)
        self.num_waypoints_k = int(cfg.planner.num_waypoints_k)

        self._guided_controllers_valid = False
        self._last_path_devs: Dict[int, float] = {}
        self._guided_ready = not bool(defer_initial_plan)
        super().__init__(
            cfg=cfg,
            has_path_context=True,
            lightweight_telemetry=lightweight_telemetry,
            build_state=build_state,
        )
        self._guided_ready = True

    def _build_planner(
        self,
        d_safe_override: Optional[float] = None,
        margin_override: Optional[float] = None,
    ):
        d_safe_val = self.cfg.physics.d_safe if d_safe_override is None else float(d_safe_override)
        margin_val = self.cfg.physics.obstacle_margin if margin_override is None else float(margin_override)
        if self.planner_type == "hpa":
            return HierarchicalAStar(
                obstacles=self.active_obstacles,
                bounds=self.bounds,
                grid_res=self.voxel_resolution,
                region_size=self.region_size,
                d_safe=d_safe_val,
                obstacle_margin=margin_val,
                max_abstract_expansions=self.cfg.planner.max_abstract_expansions,
                max_fine_expansions=self.cfg.planner.max_fine_expansions,
            )
        return AStar3DPlanner(
            obstacles=self.active_obstacles,
            bounds=self.bounds,
            grid_res=self.voxel_resolution,
            d_safe=d_safe_val,
            obstacle_margin=margin_val,
        )

    def _plan_single_uav(self, start: np.ndarray, goal: np.ndarray) -> Dict[str, Any]:
        t0 = time.perf_counter()
        waypoints, _, explored = self.planner.plan_path_with_details(start, goal)
        abs_exp = int(getattr(self.planner, "abstract_expansions", 0))
        fine_exp = int(getattr(self.planner, "fine_expansions", getattr(self.planner, "last_expansions", 0)))
        used_fallback = bool(getattr(self.planner, "used_fallback", False))
        if not self.lightweight_telemetry:
            region_route = list(getattr(self.planner, "region_route", []))
            abstract_path = [np.copy(p) for p in getattr(self.planner, "abstract_path", [])]
            portals_used = [np.copy(p) for p in getattr(self.planner, "portals_used", [])]
        else:
            region_route, abstract_path, portals_used = [], [], []
            explored = []

        used_tight_margin = False
        if waypoints is None:
            tight_planner = self._build_planner(d_safe_override=0.0, margin_override=self.cfg.physics.obstacle_margin)
            waypoints, _, explored_fb = tight_planner.plan_path_with_details(start, goal)
            abs_exp += int(getattr(tight_planner, "abstract_expansions", 0))
            fine_exp += int(getattr(tight_planner, "fine_expansions", getattr(tight_planner, "last_expansions", 0)))
            used_tight_margin = bool(waypoints is not None)
            used_fallback = bool(used_fallback or used_tight_margin or getattr(tight_planner, "used_fallback", False))
            if waypoints is not None and not self.lightweight_telemetry:
                region_route = list(getattr(tight_planner, "region_route", []))
                abstract_path = [np.copy(p) for p in getattr(tight_planner, "abstract_path", [])]
                portals_used = [np.copy(p) for p in getattr(tight_planner, "portals_used", [])]
                explored = explored_fb

        dt_ms = (time.perf_counter() - t0) * 1000.0
        path_valid = waypoints is not None and len(waypoints) >= 2
        planned_len = (
            float(sum(np.linalg.norm(b - a) for a, b in zip(waypoints, waypoints[1:])))
            if path_valid
            else 0.0
        )
        return {
            "waypoints": waypoints if path_valid else [],
            "path_valid": path_valid,
            "planned_length": planned_len,
            "planning_time_ms": dt_ms,
            "abstract_expansions": abs_exp,
            "fine_expansions": fine_exp,
            "used_fallback": used_fallback,
            "used_tight_margin": used_tight_margin,
            "region_route": region_route,
            "abstract_path": abstract_path,
            "portals_used": portals_used,
            "explored_nodes": explored,
        }

    def _init_planners_and_controllers(self) -> None:
        self.planner = self._build_planner()
        self.cold_start_prep_ms: float = float(getattr(self.planner, "cold_start_prep_ms", 0.0))
        self.graph_memory_bytes: int = int(getattr(self.planner, "graph_memory_bytes", 0))
        self.static_cache_hit: bool = bool(
            getattr(self.planner, "static_graph_hit", getattr(self.planner, "static_grid_hit", False))
        )

        self.controllers: Dict[int, PurePursuit3DController] = {}
        self.global_paths: Dict[int, List[np.ndarray]] = {}
        self.path_valid: Dict[int, bool] = {}
        self.planned_path_lengths: Dict[int, float] = {}
        self.planning_times_ms: Dict[int, float] = {}
        self.cached_query_times_ms: Dict[int, float] = {}
        self.replanning_times_ms: Dict[int, float] = {j: 0.0 for j in range(self.num_uavs)}
        self.abstract_expansions: Dict[int, int] = {}
        self.fine_expansions: Dict[int, int] = {}
        self.planning_fallbacks: Dict[int, bool] = {}
        self.planning_tight_margin_fallbacks: Dict[int, bool] = {}
        self.region_routes: Dict[int, List[Tuple[int, int, int]]] = {}
        self.abstract_paths: Dict[int, List[np.ndarray]] = {}
        self.portals_used: Dict[int, List[np.ndarray]] = {}
        self.explored_nodes_map: Dict[int, List[Tuple[float, float, float]]] = {}
        self.replanning_counts: Dict[int, int] = {j: 0 for j in range(self.num_uavs)}
        self.stall_counters: Dict[int, int] = {j: 0 for j in range(self.num_uavs)}
        self._prev_rem_path_dist: Dict[int, float] = {}
        self._last_path_devs = {j: 0.0 for j in range(self.num_uavs)}
        self.reference_actions: Dict[int, np.ndarray] = {}
        self.reference_disps: Dict[int, np.ndarray] = {}
        self.active_wp_indices: Dict[int, int] = {}
        self.tracker_statuses: Dict[int, str] = {}
        self.last_ref_tracker_ms: float = 0.0
        self.cumulative_ref_tracker_ms: float = 0.0
        self.last_step_replan_ms: float = 0.0

        for j in range(self.num_uavs):
            res = self._plan_single_uav(self.positions[j], self.stations[j])
            self.global_paths[j] = res["waypoints"]
            self.path_valid[j] = res["path_valid"]
            self.planned_path_lengths[j] = res["planned_length"]
            self.planning_times_ms[j] = res["planning_time_ms"]
            self.cached_query_times_ms[j] = res["planning_time_ms"]
            self.abstract_expansions[j] = res["abstract_expansions"]
            self.fine_expansions[j] = res["fine_expansions"]
            self.planning_fallbacks[j] = res["used_fallback"]
            self.planning_tight_margin_fallbacks[j] = res["used_tight_margin"]
            self.region_routes[j] = res["region_route"]
            self.abstract_paths[j] = res["abstract_path"]
            self.portals_used[j] = res["portals_used"]
            self.explored_nodes_map[j] = res["explored_nodes"]

            ctrl = PurePursuit3DController(
                waypoints=res["waypoints"],
                v_max=self.cfg.physics.v_max,
                lookahead_dist=self.cfg.planner.lookahead_dist,
                acceptance_radius=self.cfg.physics.reach_tolerance,
                decel_dist=self.cfg.planner.decel_dist,
                a_max=self.cfg.physics.a_max,
            )
            self.controllers[j] = ctrl
            if res["path_valid"]:
                dev, rem = compute_path_deviation_and_remaining(
                    self.positions[j], res["waypoints"], 0, polyline=ctrl.polyline
                )
                self._prev_rem_path_dist[j] = rem
                self._last_path_devs[j] = dev
            else:
                self._prev_rem_path_dist[j] = 0.0
                self._last_path_devs[j] = 0.0

        self._guided_controllers_valid = True
        self._refresh_reference_commands()

    def _refresh_reference_commands(self) -> None:
        t_ref0 = time.perf_counter()
        dt = self.cfg.physics.delta_t
        v_max = max(1e-6, float(self.cfg.physics.v_max))
        reach_tol = self.cfg.physics.reach_tolerance
        for j in range(self.num_uavs):
            pos = self.positions[j]
            dist_goal = float(np.linalg.norm(pos - self.stations[j]))
            if self.arrived_flags[j] or dist_goal <= reach_tol:
                self.reference_actions[j] = np.zeros(3, dtype=np.float32)
                self.reference_disps[j] = np.zeros(3, dtype=np.float32)
                self.active_wp_indices[j] = max(0, len(self.controllers[j].waypoints) - 1)
                self.tracker_statuses[j] = "GOAL_REACHED"
                continue

            if not self.path_valid[j] or len(self.controllers[j].waypoints) < 2:
                self.reference_actions[j] = np.zeros(3, dtype=np.float32)
                self.reference_disps[j] = np.zeros(3, dtype=np.float32)
                self.active_wp_indices[j] = 0
                self.tracker_statuses[j] = "NO_PATH_FOUND"
                continue

            _, cmd_vel, wp_idx, trk_status = self.controllers[j].step(pos, dt=dt)
            self.reference_actions[j] = np.clip(cmd_vel / v_max, -1.0, 1.0).astype(np.float32)
            self.reference_disps[j] = (cmd_vel * dt).astype(np.float32)
            self.active_wp_indices[j] = int(wp_idx)
            self.tracker_statuses[j] = trk_status
        ref_ms = (time.perf_counter() - t_ref0) * 1000.0
        self.last_ref_tracker_ms = ref_ms
        self.cumulative_ref_tracker_ms += ref_ms

    def _maybe_replan_uav(self, j: int, current_dev: float) -> bool:
        if self.arrived_flags[j]:
            return False
        need_replan = (
            (self.path_valid[j] and current_dev > self.cfg.planner.replan_deviation_threshold)
            or (self.tracker_statuses.get(j) == "CONTROLLER_STALLED")
            or (self.stall_counters[j] >= self.cfg.planner.stall_steps_threshold)
        )
        if not need_replan:
            return False

        pos = self.positions[j]
        res = self._plan_single_uav(pos, self.stations[j])
        self.replanning_counts[j] += 1
        self.replanning_times_ms[j] += res["planning_time_ms"]
        self.last_step_replan_ms += float(res["planning_time_ms"])
        self.planning_times_ms[j] += res["planning_time_ms"]
        self.abstract_expansions[j] += res["abstract_expansions"]
        self.fine_expansions[j] += res["fine_expansions"]
        self.planning_fallbacks[j] = self.planning_fallbacks[j] or res["used_fallback"]
        self.planning_tight_margin_fallbacks[j] = self.planning_tight_margin_fallbacks.get(j, False) or res["used_tight_margin"]
        self.stall_counters[j] = 0

        if res["path_valid"]:
            self.global_paths[j] = res["waypoints"]
            self.path_valid[j] = True
            self.controllers[j].reset_tracking(res["waypoints"])
            if not self.lightweight_telemetry:
                self.region_routes[j] = res["region_route"]
                self.abstract_paths[j] = res["abstract_path"]
                self.portals_used[j] = res["portals_used"]
            dev, rem = compute_path_deviation_and_remaining(
                pos, res["waypoints"], 0, polyline=self.controllers[j].polyline
            )
            self._prev_rem_path_dist[j] = rem
            self._last_path_devs[j] = dev
        else:
            self.global_paths[j] = []
            self.path_valid[j] = False
            self.controllers[j].reset_tracking([])
            self._prev_rem_path_dist[j] = 0.0
            self._last_path_devs[j] = 0.0
        return True

    def reset(
        self,
        seed: Optional[int] = None,
        scenario_mode: str = "default",
        curriculum_ratio: float = 1.0,
        start_positions: Optional[Dict[int, np.ndarray]] = None,
        goal_positions: Optional[Dict[int, np.ndarray]] = None,
        obstacles: Optional[List[Any]] = None,
    ) -> Tuple[Dict[int, np.ndarray], np.ndarray]:
        self._guided_controllers_valid = False
        self._reset_world(
            seed=seed,
            scenario_mode=scenario_mode,
            curriculum_ratio=curriculum_ratio,
            start_positions=start_positions,
            goal_positions=goal_positions,
            obstacles=obstacles,
        )
        if getattr(self, "_guided_ready", False):
            self._init_planners_and_controllers()
        state = self._get_global_state() if self.build_state else np.zeros(self.state_dim, dtype=np.float32)
        return self._get_observations(), state

    def _get_observations(self) -> Dict[int, np.ndarray]:
        t_obs0 = time.perf_counter()
        rem_time = max(0.0, float(self.episode_length - self.current_step)) / max(1.0, float(self.episode_length))
        if self.cfg.physics.terminate_on_collision:
            peer_alive = {j: not self.collided_uavs.get(j, False) for j in range(self.num_uavs)}
        else:
            peer_alive = {j: True for j in range(self.num_uavs)}
        controllers_ready = getattr(self, "_guided_controllers_valid", False)
        scans = self._last_obs_scans
        devs = self._last_path_devs
        out = {
            j: build_navigation_uav_obs(
                spec=self.obs_spec,
                uav_id=j,
                positions=self.positions,
                velocities=self.velocities,
                goal_pos=self.stations[j],
                obstacles=self._obs_table,
                arrived=self.arrived_flags.get(j, False),
                remaining_time_frac=rem_time,
                waypoints=self.controllers[j].waypoints if controllers_ready else [],
                active_wp_idx=self.active_wp_indices.get(j, 0) if controllers_ready else 0,
                ref_disp=self.reference_disps.get(j, np.zeros(3, dtype=np.float32)) if controllers_ready else np.zeros(3, dtype=np.float32),
                path_valid=self.path_valid.get(j, False) if controllers_ready else False,
                peer_alive=peer_alive,
                precomputed_obs_scan=scans.get(j),
                precomputed_path_dev=devs.get(j, 0.0) if controllers_ready else 0.0,
            )
            for j in range(self.num_uavs)
        }
        self.last_obs_build_ms = (time.perf_counter() - t_obs0) * 1000.0
        return out

    def _get_global_state(self) -> np.ndarray:
        rem_time = max(0.0, float(self.episode_length - self.current_step)) / max(1.0, float(self.episode_length))
        controllers_ready = getattr(self, "_guided_controllers_valid", False)
        return build_navigation_global_state(
            spec=self.obs_spec,
            positions=self.positions,
            velocities=self.velocities,
            goals=self.stations,
            obstacles=self._obs_table,
            arrived_map=self.arrived_flags,
            collided_map=self.collided_uavs,
            remaining_time_frac=rem_time,
            coarse_map_vec=self._coarse_map_vec,
            waypoints_map={j: self.controllers[j].waypoints for j in range(self.num_uavs)} if controllers_ready else None,
            active_wp_map=self.active_wp_indices if controllers_ready else None,
            ref_disps=self.reference_disps if controllers_ready else None,
            path_valid_map=self.path_valid if controllers_ready else None,
            precomputed_obs_scans=self._last_obs_scans,
            precomputed_path_devs=self._last_path_devs if controllers_ready else None,
        )

    def step(
        self,
        actions: Dict[int, Any],
    ) -> Tuple[Dict[int, np.ndarray], np.ndarray, float, bool, Dict[str, Any]]:
        p_cfg = self.cfg.physics
        r_cfg = self.cfg.rewards
        max_disp = p_cfg.v_max * p_cfg.delta_t
        prev_positions = {j: self.positions[j].copy() for j in range(self.num_uavs)}
        prev_dists = {j: float(np.linalg.norm(prev_positions[j] - self.stations[j])) for j in range(self.num_uavs)}

        applied_actions: Dict[int, np.ndarray] = {}
        cmd_records: Dict[int, Dict[str, Any]] = {}
        for j in range(self.num_uavs):
            raw_corr = self._extract_move_action(actions[j])
            comb = combine_guided_movement(
                ref_action=self.reference_actions.get(j, np.zeros(3, dtype=np.float32)),
                raw_correction=raw_corr,
                dist_to_goal=prev_dists[j],
                arrived=self.arrived_flags[j],
                path_valid=self.path_valid.get(j, False),
                reach_tolerance=p_cfg.reach_tolerance,
                decel_dist=self.cfg.planner.decel_dist,
                residual_weight=self.residual_weight,
                residual_max_ratio=self.residual_max_ratio,
                apply_terminal_damping=self.apply_terminal_damping,
            )
            cmd_records[j] = comb
            applied_actions[j] = comb["combined_action"]

        # Single physics transition (zero duplicate obs/global_state build!)
        t_phys0 = time.perf_counter()
        total_reward, base_done, info = self._step_physics(applied_actions)
        self.last_step_physics_ms = (time.perf_counter() - t_phys0) * 1000.0

        if str(r_cfg.reward_profile).lower() == "shaped" and float(self.residual_weight) > 0.0:
            res_effort_per_uav: Dict[int, float] = {}
            w_res_idle = float(getattr(r_cfg, "w_residual_idle", -0.35))
            w_res_conf = float(getattr(r_cfg, "w_residual_conflict", -0.02))
            was_arr_map = info.get("was_arrived", {})
            for j in range(self.num_uavs):
                if (was_arr_map.get(j, False) and p_cfg.stop_on_arrival) or self.arrived_flags[j]:
                    continue
                c_norm = float(np.linalg.norm(cmd_records[j]["bounded_correction"]))
                if self._last_conflict_flags.get(j, False):
                    res_effort_per_uav[j] = w_res_conf * (c_norm * c_norm)
                else:
                    res_effort_per_uav[j] = w_res_idle * (math.sqrt(c_norm * c_norm + 1e-4) - 0.01)
            if res_effort_per_uav:
                tot_res_effort = float(sum(res_effort_per_uav.values()))
                total_reward = float(total_reward + tot_res_effort)
                info["reward_components"]["smoothness"] = float(
                    info["reward_components"].get("smoothness", 0.0) + tot_res_effort
                )
                sharing = str(getattr(r_cfg, "reward_sharing", "matched_team")).lower().strip()
                for j in range(self.num_uavs):
                    if not (was_arr_map.get(j, False) and p_cfg.stop_on_arrival):
                        delta_j = tot_res_effort if sharing in ("matched_team", "team") else float(res_effort_per_uav.get(j, 0.0))
                        info["individual_rewards"][j] = float(info["individual_rewards"][j] + delta_j)

        # Single-pass polyline check after physics + optional shaped residual effort
        executed_disps: Dict[int, np.ndarray] = {}
        path_deviations: Dict[int, float] = {}
        path_progress: Dict[int, float] = {}
        ablation_delta = 0.0
        comp_path_prog_sum = 0.0
        comp_dev_sum = 0.0
        is_corridor = (r_cfg.reward_mode == "corridor_ablation")
        self.last_step_replan_ms = 0.0

        for j in range(self.num_uavs):
            exec_disp = (self.positions[j] - prev_positions[j]).astype(np.float32)
            executed_disps[j] = exec_disp
            if not self.arrived_flags[j] and self.path_valid.get(j, False):
                if float(np.linalg.norm(exec_disp)) < 0.1 and float(np.linalg.norm(self.reference_disps[j])) > 0.3:
                    self.stall_counters[j] += 1
                else:
                    self.stall_counters[j] = 0
            else:
                self.stall_counters[j] = 0

            # Compute deviation ONCE via cached polyline before checking replanning
            ctrl = self.controllers[j]
            wps = ctrl.waypoints
            if self.path_valid.get(j, False) and len(wps) >= 2:
                dev_m, rem_m = compute_path_deviation_and_remaining(
                    self.positions[j], wps, self.active_wp_indices.get(j, 0), polyline=ctrl.polyline
                )
            else:
                dev_m, rem_m = 0.0, 0.0

            replanned_this_step = self._maybe_replan_uav(j, dev_m)
            if replanned_this_step:
                wps = self.controllers[j].waypoints
                if self.path_valid.get(j, False) and len(wps) >= 2:
                    dev_m = self._last_path_devs[j]
                    rem_m = self._prev_rem_path_dist[j]
                else:
                    dev_m, rem_m = 0.0, 0.0

            if self.path_valid.get(j, False) and len(wps) >= 2:
                path_deviations[j] = dev_m
                self._last_path_devs[j] = dev_m
                path_progress[j] = float(self.active_wp_indices.get(j, 0)) / float(max(1, len(wps) - 1))
                delta_rem = 0.0 if replanned_this_step else (self._prev_rem_path_dist[j] - rem_m)
                self._prev_rem_path_dist[j] = rem_m

                if is_corridor:
                    r_pp = r_cfg.w_path_progress * delta_rem
                    r_dv = r_cfg.w_deviation * max(0.0, dev_m - r_cfg.deviation_tolerance)
                    info["individual_rewards"][j] = float(info["individual_rewards"][j] + r_pp + r_dv)
                    comp_path_prog_sum += r_pp
                    comp_dev_sum += r_dv
                    ablation_delta += r_pp + r_dv
            else:
                path_deviations[j] = 0.0
                self._last_path_devs[j] = 0.0
                path_progress[j] = 0.0

        if is_corridor:
            total_reward = float(total_reward + ablation_delta)
            sharing = str(getattr(r_cfg, "reward_sharing", "matched_team")).lower().strip()
            if sharing in ("matched_team", "team"):
                was_arr = info.get("was_arrived", {})
                for j in range(self.num_uavs):
                    if not (was_arr.get(j, False) and p_cfg.stop_on_arrival):
                        info["individual_rewards"][j] = float(total_reward)
        info["reward_components"]["path_progress"] = float(comp_path_prog_sum)
        info["reward_components"]["deviation"] = float(comp_dev_sum)

        # Advance reference controller first, then build obs + state ONCE
        self._refresh_reference_commands()
        obs = self._get_observations()
        state = self._get_global_state() if self.build_state else np.zeros(self.state_dim, dtype=np.float32)

        info["effective_residual_weight"] = self.residual_weight
        info["planner_type"] = self.planner_type
        info["cold_start_prep_ms"] = self.cold_start_prep_ms
        info["graph_memory_bytes"] = self.graph_memory_bytes
        info["static_cache_hit"] = self.static_cache_hit
        info["ref_tracker_time_ms"] = self.last_ref_tracker_ms
        info["step_replan_time_ms"] = self.last_step_replan_ms
        info["obs_build_time_ms"] = float(self.last_obs_scan_ms + self.last_obs_build_ms)
        info["step_physics_time_ms"] = float(self.last_step_physics_ms)
        info["mean_ref_action_norm"] = float(np.mean([np.linalg.norm(cmd_records[j]["reference_action"]) for j in range(self.num_uavs)]))
        info["mean_learned_correction_norm"] = float(np.mean([np.linalg.norm(cmd_records[j]["bounded_correction"]) for j in range(self.num_uavs)]))
        info["mean_weighted_correction_norm"] = float(np.mean([np.linalg.norm(cmd_records[j]["weighted_correction"]) for j in range(self.num_uavs)]))

        if not self.lightweight_telemetry:
            info["reference_disps"] = {j: (cmd_records[j]["reference_action"] * max_disp).astype(np.float32) for j in range(self.num_uavs)}
            info["learned_corrections"] = {j: (cmd_records[j]["bounded_correction"] * max_disp).astype(np.float32) for j in range(self.num_uavs)}
            info["weighted_corrections"] = {j: (cmd_records[j]["weighted_correction"] * max_disp).astype(np.float32) for j in range(self.num_uavs)}
            info["combined_disps"] = {j: (cmd_records[j]["combined_action"] * max_disp).astype(np.float32) for j in range(self.num_uavs)}
            info["executed_disps"] = {j: executed_disps[j].copy() for j in range(self.num_uavs)}
            info["path_deviations"] = path_deviations
            info["path_progress"] = path_progress
            info["active_waypoints"] = dict(self.active_wp_indices)
            info["tracker_statuses"] = dict(self.tracker_statuses)
            info["replanning_counts"] = dict(self.replanning_counts)
            info["replanning_times_ms"] = dict(self.replanning_times_ms)
            info["cached_query_times_ms"] = dict(self.cached_query_times_ms)
            info["planning_fallbacks"] = dict(self.planning_fallbacks)
            info["planning_tight_margin_fallbacks"] = dict(self.planning_tight_margin_fallbacks)
            info["abstract_expansions"] = dict(self.abstract_expansions)
            info["fine_expansions"] = dict(self.fine_expansions)
            info["planning_times_ms"] = dict(self.planning_times_ms)
            info["planned_path_lengths"] = dict(self.planned_path_lengths)
            info["region_routes"] = {j: list(self.region_routes[j]) for j in range(self.num_uavs)}
            info["abstract_paths"] = {j: [np.copy(p) for p in self.abstract_paths[j]] for j in range(self.num_uavs)}
            info["portals_used"] = {j: [np.copy(p) for p in self.portals_used[j]] for j in range(self.num_uavs)}

        return obs, state, total_reward, base_done, info
