"""Navigation-Only Gymnasium Multi-Agent Environment for 3D Multi-UAV Path Planning.

Supports simultaneous 4-UAV operation (plus diagnostic 1-UAV debugging when explicitly
enabled), Zeng et al. (2019) rotary-wing propulsion aerodynamics, continuous swept
collision filtering, validated collision-free initializations, and normalized
navigation-only rewards. Zero MEC or task-offloading dependencies.
"""

from typing import Any, Dict, List, Optional, Tuple
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from config import ENV_PRESETS, MasterConfig
from env.aerodynamics import AerodynamicsModel
from env.geometry import (
    compute_min_obstacle_clearance_3d,
    is_point_valid_3d,
    normalize_obstacles,
)
from env.observation_builder import (
    NavigationObservationSpec,
    build_navigation_global_state,
    build_navigation_uav_obs,
    compute_coarse_obstacle_grid,
    compute_obstacle_clearance_tangent,
)
from env.safety_filter import SafetyFilter


class MultiUAVEnv(gym.Env):
    """Simultaneous Multi-UAV 3D Navigation Environment (Navigation-Only)."""

    metadata = {"render_modes": ["human"]}

    def __init__(self, cfg: Optional[MasterConfig] = None, has_path_context: bool = False):
        super().__init__()
        self.cfg = cfg or MasterConfig()
        self.num_uavs = int(self.cfg.physics.num_uavs)
        allow_single = bool(getattr(self.cfg.perception, "allow_single_uav_diagnostic", False))
        if self.num_uavs != 4 and not (allow_single and self.num_uavs == 1):
            raise ValueError(
                f"MultiUAVEnv enforces 4-UAV operation by default (got num_uavs={self.num_uavs}). "
                f"For Stage-1 single-UAV diagnostic debugging, set cfg.perception.allow_single_uav_diagnostic=True."
            )

        self.episode_length = int(self.cfg.mappo.episode_length)
        self.current_step = 0
        self.bounds = (
            float(self.cfg.airspace.x_min),
            float(self.cfg.airspace.x_max),
            float(self.cfg.airspace.y_min),
            float(self.cfg.airspace.y_max),
            float(self.cfg.airspace.z_min),
            float(self.cfg.airspace.z_max),
        )
        self.active_obstacles: List[Any] = list(self.cfg.airspace.obstacles)

        # Rotary-wing propulsion aerodynamics
        self.aero = AerodynamicsModel(
            P_0=self.cfg.physics.P_0,
            P_i=self.cfg.physics.P_i,
            U_tip=self.cfg.physics.U_tip,
            v_0=self.cfg.physics.v_0,
            d_0=self.cfg.physics.d_0,
            rho=self.cfg.physics.rho,
            s=self.cfg.physics.s,
            A=self.cfg.physics.A,
            v_max=self.cfg.physics.v_max,
        )

        self.safety = SafetyFilter(
            obstacles=self.active_obstacles,
            d_safe=self.cfg.physics.d_safe,
            obstacle_margin=self.cfg.physics.obstacle_margin,
            bounds=self.bounds,
        )

        # Pure continuous 3D movement action space per UAV
        max_disp = self.cfg.physics.v_max * self.cfg.physics.delta_t
        self.action_spaces = {
            j: spaces.Box(low=-max_disp, high=max_disp, shape=(3,), dtype=np.float32)
            for j in range(self.num_uavs)
        }

        self.obs_spec = NavigationObservationSpec(
            num_uavs=self.num_uavs,
            has_path_context=bool(has_path_context),
            num_waypoints_k=int(self.cfg.planner.num_waypoints_k),
            max_sensed_obstacles=int(self.cfg.perception.max_sensed_obstacles),
            sensing_radius=float(self.cfg.perception.sensing_radius),
            bounds=self.bounds,
            v_max=float(self.cfg.physics.v_max),
            delta_t=float(self.cfg.physics.delta_t),
            d_safe=float(self.cfg.physics.d_safe),
        )
        self.obs_dim = self.obs_spec.obs_dim
        self.state_dim = self.obs_spec.critic_state_dim
        self.observation_spaces = {
            j: spaces.Box(low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32)
            for j in range(self.num_uavs)
        }

        # Default symmetric destinations around mission_center
        cx, cy, cz = self.cfg.airspace.mission_center
        self.stations: Dict[int, np.ndarray] = {}
        for j in range(self.num_uavs):
            angle = j * (2.0 * np.pi / max(1, self.num_uavs))
            self.stations[j] = np.array([
                cx + self.cfg.physics.station_radius * np.cos(angle),
                cy + self.cfg.physics.station_radius * np.sin(angle),
                cz,
            ], dtype=np.float32)

        self._coarse_map_vec = compute_coarse_obstacle_grid(
            self.active_obstacles, self.bounds, self.obs_spec.coarse_map_shape, self.cfg.physics.obstacle_margin
        )
        self.reset(seed=42)

    def verify_station_feasibility(self) -> bool:
        """Verifies all destinations lie within airspace bounds and outside obstacles."""
        margin = self.cfg.physics.obstacle_margin
        for pos in self.stations.values():
            if not is_point_valid_3d(pos, self.active_obstacles, bounds=self.bounds, margin=margin):
                return False
        return True

    def _is_pos_outside_obstacles(self, p: np.ndarray, margin: float = 4.0) -> bool:
        return is_point_valid_3d(p, self.active_obstacles, bounds=self.bounds, margin=margin)

    def _is_valid_spawn(self, p: np.ndarray, existing: List[np.ndarray], obs_margin: float, min_sep: float) -> bool:
        if not is_point_valid_3d(p, self.active_obstacles, bounds=self.bounds, margin=obs_margin):
            return False
        for other in existing:
            if float(np.linalg.norm(p - other)) < min_sep:
                return False
        return True

    def _repair_or_sample_point(
        self,
        candidate: np.ndarray,
        existing: List[np.ndarray],
        obs_margin: float,
        min_sep: float,
        rng: np.random.RandomState,
        z_range: Tuple[float, float] = (15.0, 75.0),
    ) -> np.ndarray:
        x0, x1, y0, y1, z0, z1 = self.bounds
        cand = np.array([
            np.clip(candidate[0], x0 + 5.0, x1 - 5.0),
            np.clip(candidate[1], y0 + 5.0, y1 - 5.0),
            np.clip(candidate[2], z0 + 5.0, z1 - 5.0),
        ], dtype=np.float32)
        if self._is_valid_spawn(cand, existing, obs_margin, min_sep):
            return cand

        for radius in (5.0, 10.0, 16.0, 24.0, 32.0):
            for angle in np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False):
                for dz in (0.0, 12.0, -12.0, 24.0):
                    probe = np.array([
                        np.clip(cand[0] + radius * np.cos(angle), x0 + 8.0, x1 - 8.0),
                        np.clip(cand[1] + radius * np.sin(angle), y0 + 8.0, y1 - 8.0),
                        np.clip(cand[2] + dz, z0 + 8.0, z1 - 8.0),
                    ], dtype=np.float32)
                    if self._is_valid_spawn(probe, existing, obs_margin, min_sep):
                        return probe

        for _ in range(300):
            probe = np.array([
                float(rng.uniform(x0 + 15.0, x1 - 15.0)),
                float(rng.uniform(y0 + 15.0, y1 - 15.0)),
                float(rng.uniform(max(z0 + 8.0, z_range[0]), min(z1 - 8.0, z_range[1]))),
            ], dtype=np.float32)
            if self._is_valid_spawn(probe, existing, obs_margin, min_sep):
                return probe
        return cand

    @staticmethod
    def _generate_unseen_obstacles(
        bounds: Tuple[float, float, float, float, float, float],
        rng: np.random.RandomState,
        num_obstacles: int = 10,
    ) -> List[Any]:
        x0, x1, y0, y1, z0, z1 = bounds
        obs_list: List[Any] = []
        for _ in range(num_obstacles):
            if rng.rand() < 0.75:
                cx = float(rng.uniform(x0 + 30.0, x1 - 30.0))
                cy = float(rng.uniform(y0 + 30.0, y1 - 30.0))
                r = float(rng.uniform(8.0, 14.0))
                h = float(rng.uniform(45.0, min(92.0, z1 - 5.0)))
                obs_list.append((round(cx, 2), round(cy, 2), round(r, 2), round(h, 2)))
            else:
                cx = float(rng.uniform(x0 + 30.0, x1 - 30.0))
                cy = float(rng.uniform(y0 + 30.0, y1 - 30.0))
                cz = float(rng.uniform(z0 + 25.0, z1 - 25.0))
                r = float(rng.uniform(10.0, 16.0))
                obs_list.append({"type": "sphere", "cx": round(cx, 2), "cy": round(cy, 2), "cz": round(cz, 2), "radius": round(r, 2)})
        return obs_list

    def _select_obstacles_for_mode(self, scenario_mode: str, obstacles_override: Optional[List[Any]]) -> List[Any]:
        if obstacles_override is not None:
            return [dict(o) if isinstance(o, dict) else tuple(o) for o in obstacles_override]
        if scenario_mode == "obstacle_free":
            return []
        if scenario_mode == "sparse":
            return list(ENV_PRESETS["benchmark"])
        if scenario_mode == "dense":
            return list(ENV_PRESETS["metropolis"])
        if scenario_mode == "unseen":
            return self._generate_unseen_obstacles(self.bounds, self.rng, num_obstacles=10)
        return list(self.cfg.airspace.obstacles)

    def reset(
        self,
        seed: Optional[int] = None,
        scenario_mode: str = "default",
        curriculum_ratio: float = 1.0,
        start_positions: Optional[Dict[int, np.ndarray]] = None,
        goal_positions: Optional[Dict[int, np.ndarray]] = None,
        obstacles: Optional[List[Any]] = None,
    ) -> Tuple[Dict[int, np.ndarray], np.ndarray]:
        self.rng = np.random.RandomState(seed if seed is not None else 42)
        self.current_step = 0

        # Refresh active obstacles and safety filter if scenario changes map layout
        new_obs = self._select_obstacles_for_mode(scenario_mode, obstacles)
        self.active_obstacles = new_obs
        self.safety = SafetyFilter(
            obstacles=self.active_obstacles,
            d_safe=self.cfg.physics.d_safe,
            obstacle_margin=self.cfg.physics.obstacle_margin,
            bounds=self.bounds,
        )
        self._coarse_map_vec = compute_coarse_obstacle_grid(
            self.active_obstacles, self.bounds, self.obs_spec.coarse_map_shape, self.cfg.physics.obstacle_margin
        )

        cx, cy, cz = self.cfg.airspace.mission_center
        x0, x1, y0, y1, z0, z1 = self.bounds
        nominal_start_radius = self.cfg.physics.start_radius
        station_radius = self.cfg.physics.station_radius
        curriculum_ratio = float(np.clip(curriculum_ratio, 0.0, 1.0))
        init_radius = station_radius + curriculum_ratio * (nominal_start_radius - station_radius)

        spawn_margin = (self.cfg.physics.d_safe / 2.0) + self.cfg.physics.obstacle_margin
        min_sep = max(self.cfg.physics.d_safe + 0.5, 8.5)

        self.positions: Dict[int, np.ndarray] = {}
        self.velocities: Dict[int, np.ndarray] = {}
        raw_starts: Dict[int, np.ndarray] = {}
        raw_goals: Dict[int, np.ndarray] = {}

        if start_positions is not None and goal_positions is not None:
            for j in range(self.num_uavs):
                raw_starts[j] = np.asarray(start_positions[j], dtype=np.float32)
                raw_goals[j] = np.asarray(goal_positions[j], dtype=np.float32)
        elif scenario_mode in ("nav_general", "cluttered", "unseen", "sparse", "dense", "obstacle_free"):
            for j in range(self.num_uavs):
                raw_starts[j] = np.array([
                    float(self.rng.uniform(x0 + 20.0, x1 - 20.0)),
                    float(self.rng.uniform(y0 + 20.0, y1 - 20.0)),
                    float(self.rng.uniform(max(z0 + 10.0, 15.0), min(z1 - 15.0, 65.0))),
                ], dtype=np.float32)
                raw_goals[j] = np.array([
                    float(self.rng.uniform(x0 + 20.0, x1 - 20.0)),
                    float(self.rng.uniform(y0 + 20.0, y1 - 20.0)),
                    float(self.rng.uniform(max(z0 + 10.0, 15.0), min(z1 - 15.0, 65.0))),
                ], dtype=np.float32)
        elif scenario_mode == "crossing" and self.num_uavs == 4:
            pad_x = 0.15 * (x1 - x0)
            pad_y = 0.15 * (y1 - y0)
            z_alt = float(np.clip(cz, z0 + 15.0, z1 - 15.0))
            starts_list = [[x0 + pad_x, y0 + pad_y, z_alt], [x1 - pad_x, y0 + pad_y, z_alt], [x1 - pad_x, y1 - pad_y, z_alt], [x0 + pad_x, y1 - pad_y, z_alt]]
            goals_list = [[x1 - pad_x, y1 - pad_y, z_alt], [x0 + pad_x, y1 - pad_y, z_alt], [x0 + pad_x, y0 + pad_y, z_alt], [x1 - pad_x, y0 + pad_y, z_alt]]
            for j in range(4):
                raw_starts[j] = np.array(starts_list[j], dtype=np.float32)
                raw_goals[j] = np.array(goals_list[j], dtype=np.float32)
        elif scenario_mode == "corridor" and self.num_uavs == 4:
            z_alt = float(np.clip(cz, z0 + 15.0, z1 - 15.0))
            y_offsets = [-18.0, -6.0, 6.0, 18.0]
            for j in range(4):
                raw_starts[j] = np.array([x0 + 22.0, cy + y_offsets[j], z_alt], dtype=np.float32)
                raw_goals[j] = np.array([x1 - 22.0, cy + y_offsets[j], z_alt], dtype=np.float32)
        elif scenario_mode == "opposing" and self.num_uavs == 4:
            z_alt = float(np.clip(cz, z0 + 15.0, z1 - 15.0))
            raw_starts = {
                0: np.array([x0 + 22.0, cy - 10.0, z_alt], dtype=np.float32),
                1: np.array([x1 - 22.0, cy - 10.0, z_alt], dtype=np.float32),
                2: np.array([x0 + 22.0, cy + 10.0, z_alt], dtype=np.float32),
                3: np.array([x1 - 22.0, cy + 10.0, z_alt], dtype=np.float32),
            }
            raw_goals = {
                0: np.array([x1 - 22.0, cy - 10.0, z_alt], dtype=np.float32),
                1: np.array([x0 + 22.0, cy - 10.0, z_alt], dtype=np.float32),
                2: np.array([x1 - 22.0, cy + 10.0, z_alt], dtype=np.float32),
                3: np.array([x0 + 22.0, cy + 10.0, z_alt], dtype=np.float32),
            }
        elif scenario_mode == "bottleneck" and self.num_uavs == 4:
            z_alt = float(np.clip(cz, z0 + 15.0, z1 - 15.0))
            raw_starts = {
                0: np.array([x0 + 25.0, cy - 35.0, z_alt], dtype=np.float32),
                1: np.array([x0 + 25.0, cy + 35.0, z_alt], dtype=np.float32),
                2: np.array([x1 - 25.0, cy - 35.0, z_alt], dtype=np.float32),
                3: np.array([x1 - 25.0, cy + 35.0, z_alt], dtype=np.float32),
            }
            raw_goals = {
                0: np.array([x1 - 25.0, cy + 10.0, z_alt], dtype=np.float32),
                1: np.array([x1 - 25.0, cy - 10.0, z_alt], dtype=np.float32),
                2: np.array([x0 + 25.0, cy + 10.0, z_alt], dtype=np.float32),
                3: np.array([x0 + 25.0, cy - 10.0, z_alt], dtype=np.float32),
            }
        else:
            rot = float(self.rng.uniform(0.0, 2.0 * np.pi)) if scenario_mode == "randomized" else 0.0
            for j in range(self.num_uavs):
                angle = j * (2.0 * np.pi / max(1, self.num_uavs)) + rot
                if scenario_mode == "randomized":
                    angle_offset = float(self.rng.uniform(-0.15, 0.15))
                    rad_offset = float(self.rng.uniform(-10.0, 10.0))
                    z_offset = float(self.rng.uniform(-20.0, 20.0))
                    raw_starts[j] = np.array([
                        cx + (init_radius + rad_offset) * np.cos(angle + angle_offset),
                        cy + (init_radius + rad_offset) * np.sin(angle + angle_offset),
                        float(np.clip(cz + z_offset, max(z0 + 10.0, 20.0), min(z1 - 10.0, 80.0))),
                    ], dtype=np.float32)
                else:
                    raw_starts[j] = np.array([
                        cx + init_radius * np.cos(angle),
                        cy + init_radius * np.sin(angle),
                        cz,
                    ], dtype=np.float32)
                raw_goals[j] = np.array([
                    cx + station_radius * np.cos(angle),
                    cy + station_radius * np.sin(angle),
                    cz,
                ], dtype=np.float32)

        accepted_starts: List[np.ndarray] = []
        accepted_goals: List[np.ndarray] = []
        for j in range(self.num_uavs):
            sp = self._repair_or_sample_point(raw_starts[j], accepted_starts, spawn_margin, min_sep, self.rng)
            self.positions[j] = sp
            accepted_starts.append(sp)

            gp = self._repair_or_sample_point(raw_goals[j], accepted_goals, spawn_margin, min_sep, self.rng)
            if scenario_mode in ("nav_general", "cluttered", "unseen", "sparse", "dense", "obstacle_free") and float(np.linalg.norm(gp - sp)) < 40.0:
                for _ in range(100):
                    cand = np.array([
                        float(self.rng.uniform(x0 + 20.0, x1 - 20.0)),
                        float(self.rng.uniform(y0 + 20.0, y1 - 20.0)),
                        float(self.rng.uniform(max(z0 + 10.0, 15.0), min(z1 - 15.0, 65.0))),
                    ], dtype=np.float32)
                    if float(np.linalg.norm(cand - sp)) >= 40.0 and self._is_valid_spawn(cand, accepted_goals, spawn_margin, min_sep):
                        gp = cand
                        break
            self.stations[j] = gp
            accepted_goals.append(gp)
            self.velocities[j] = np.zeros(3, dtype=np.float32)

        self.start_positions = {j: np.copy(self.positions[j]) for j in range(self.num_uavs)}
        self._prev_d_stations = {j: float(np.linalg.norm(self.positions[j] - self.stations[j])) for j in range(self.num_uavs)}
        self._prev_velocities = {j: np.zeros(3, dtype=np.float32) for j in range(self.num_uavs)}

        # Arrival, collision, energy, and smoothness metrics
        self.first_arrival_steps: Dict[int, Optional[int]] = {j: None for j in range(self.num_uavs)}
        self.arrival_steps = self.first_arrival_steps  # Alias
        self.arrival_times: Dict[int, Optional[float]] = {j: None for j in range(self.num_uavs)}
        self.arrived_flags: Dict[int, bool] = {j: False for j in range(self.num_uavs)}
        self.station_held: Dict[int, bool] = {j: False for j in range(self.num_uavs)}
        self.collided_uavs: Dict[int, bool] = {j: False for j in range(self.num_uavs)}

        self.energy_to_goal = {j: 0.0 for j in range(self.num_uavs)}
        self.path_length_to_goal = {j: 0.0 for j in range(self.num_uavs)}
        self.service_energy = {j: 0.0 for j in range(self.num_uavs)}
        self.total_path_length = {j: 0.0 for j in range(self.num_uavs)}
        self.cumulative_prop_energy = {j: 0.0 for j in range(self.num_uavs)}
        self.cumulative_jerk_sum = {j: 0.0 for j in range(self.num_uavs)}
        self.episode_proposed_collisions = 0
        self.episode_interventions = 0
        self.episode_actual_collisions = 0
        self._fleet_bonus_awarded = False

        return self._get_observations(), self._get_global_state()

    @staticmethod
    def _extract_move_action(act: Any) -> np.ndarray:
        if isinstance(act, dict):
            return np.asarray(act["move"], dtype=np.float32)
        return np.asarray(act, dtype=np.float32)

    def step(self, actions: Dict[int, Any]) -> Tuple[Dict[int, np.ndarray], np.ndarray, float, bool, Dict[str, Any]]:
        """Executes one synchronized multi-UAV navigation step (delta_t seconds)."""
        self.current_step += 1
        p_cfg = self.cfg.physics
        r_cfg = self.cfg.rewards
        prev_positions = {j: np.copy(self.positions[j]) for j in range(self.num_uavs)}
        prev_velocities = {j: np.copy(self.velocities[j]) for j in range(self.num_uavs)}
        max_disp = p_cfg.v_max * p_cfg.delta_t

        # 1. Simultaneous kinematic displacement integration
        proposed_pos = {}
        for j in range(self.num_uavs):
            disp = self._extract_move_action(actions[j])
            dist_now = float(np.linalg.norm(self.positions[j] - self.stations[j]))
            if (p_cfg.stop_on_arrival and self.arrived_flags[j]) or (dist_now <= p_cfg.deadband_radius):
                disp = np.zeros(3, dtype=np.float32)
            else:
                disp_norm = float(np.linalg.norm(disp))
                if disp_norm > max_disp and disp_norm > 1e-8:
                    disp = disp * (max_disp / disp_norm)
            proposed_pos[j] = self.positions[j] + disp

        # 2. Continuous safety filter & post-filter validation
        enable_filter = bool(getattr(p_cfg, "enable_safety_filter", True))
        safe_pos, interventions = self.safety.filter_trajectories(
            proposed_pos, self.positions, enable_filter=enable_filter
        )
        safety_stats = self.safety.last_stats
        self.episode_proposed_collisions += safety_stats["proposed_collisions"]
        self.episode_interventions += safety_stats["interventions"]
        self.episode_actual_collisions += safety_stats["actual_collisions"]

        # 3. Simultaneous state update, arrival consistency, smoothness, and propulsion energy
        step_prop_energy = 0.0
        per_uav_prop_energy: Dict[int, float] = {}
        per_uav_smoothness: Dict[int, float] = {}
        newly_arrived: Dict[int, bool] = {}

        for j in range(self.num_uavs):
            actual_disp = (safe_pos[j] - self.positions[j]).astype(np.float32)
            disp_dist = float(np.linalg.norm(actual_disp))
            self.total_path_length[j] += disp_dist
            self.velocities[j] = actual_disp / max(1e-6, p_cfg.delta_t)
            speed = float(np.linalg.norm(self.velocities[j]))
            self.positions[j] = safe_pos[j]

            dv_norm = float(np.linalg.norm(self.velocities[j] - prev_velocities[j])) / max(1e-6, p_cfg.v_max)
            per_uav_smoothness[j] = dv_norm
            self.cumulative_jerk_sum[j] += dv_norm

            uav_e = self.aero.energy(speed, p_cfg.delta_t)
            per_uav_prop_energy[j] = uav_e
            step_prop_energy += uav_e
            self.cumulative_prop_energy[j] += uav_e

            curr_d = float(np.linalg.norm(self.positions[j] - self.stations[j]))
            was_arr = self.arrived_flags[j]
            if not was_arr:
                self.energy_to_goal[j] += uav_e
                self.path_length_to_goal[j] += disp_dist
            else:
                self.service_energy[j] += uav_e

            if curr_d <= p_cfg.reach_tolerance:
                if self.first_arrival_steps[j] is None:
                    self.first_arrival_steps[j] = self.current_step
                    self.arrival_times[j] = float(self.current_step * p_cfg.delta_t)
                    newly_arrived[j] = True
                else:
                    newly_arrived[j] = False
                self.arrived_flags[j] = True
                self.station_held[j] = True
            else:
                newly_arrived[j] = False
                if self.first_arrival_steps[j] is not None:
                    self.station_held[j] = False
                    if not p_cfg.stop_on_arrival:
                        self.arrived_flags[j] = False

        # Track genuine physical collisions per UAV
        if safety_stats["actual_collisions"] > 0:
            norm_obs = normalize_obstacles(self.active_obstacles)
            for j in range(self.num_uavs):
                if compute_min_obstacle_clearance_3d(self.positions[j], norm_obs, margin=0.0, default_if_empty=50.0) < 0.0:
                    self.collided_uavs[j] = True
                for k in range(j + 1, self.num_uavs):
                    if float(np.linalg.norm(self.positions[j] - self.positions[k])) < p_cfg.d_safe - 1e-4:
                        self.collided_uavs[j] = True
                        self.collided_uavs[k] = True

        # 4. Navigation-only normalized reward calculation
        norm_obs = normalize_obstacles(self.active_obstacles)
        individual_rewards: Dict[int, float] = {}
        comp_sums = {
            "progress": 0.0,
            "arrival": 0.0,
            "fleet_arrival": 0.0,
            "obstacle_collision": 0.0,
            "peer_collision": 0.0,
            "intervention": 0.0,
            "near_obstacle": 0.0,
            "near_peer": 0.0,
            "boundary": 0.0,
            "energy": 0.0,
            "smoothness": 0.0,
            "time": 0.0,
            "deviation": 0.0,
        }

        for j in range(self.num_uavs):
            curr_d = float(np.linalg.norm(self.positions[j] - self.stations[j]))
            raw_prog = self._prev_d_stations[j] - curr_d

            # Detour-tolerant progress: neutralize negative Euclidean penalty when moving tangentially around nearby obstacle
            disp_vec = self.positions[j] - prev_positions[j]
            tan = compute_obstacle_clearance_tangent(
                prev_positions[j], self.stations[j], self.active_obstacles, max_influence_dist=self.cfg.perception.sensing_radius
            )
            tan_active = float(np.linalg.norm(tan)) > 0.5
            tan_prog = float(np.dot(disp_vec[:2], tan))
            if raw_prog < 0.0 and tan_active and tan_prog > 0.05:
                r_prog = r_cfg.w_progress * 0.5 * tan_prog
            else:
                r_prog = r_cfg.w_progress * raw_prog

            r_arr = r_cfg.w_arrival if newly_arrived[j] else 0.0
            r_energy = r_cfg.w_energy * per_uav_prop_energy[j]
            r_smooth = r_cfg.w_smoothness * per_uav_smoothness[j] if not self.arrived_flags[j] else 0.0
            r_time = r_cfg.w_time if not self.arrived_flags[j] else 0.0

            min_c_j = compute_min_obstacle_clearance_3d(self.positions[j], norm_obs, margin=0.0, default_if_empty=50.0)
            r_near_obs = r_cfg.w_near_obstacle * ((10.0 - max(0.0, min_c_j)) / 10.0) if min_c_j < 10.0 else 0.0

            min_peer_d = min(
                [float(np.linalg.norm(self.positions[j] - self.positions[k])) for k in range(self.num_uavs) if k != j],
                default=100.0,
            )
            peer_thresh = 1.5 * p_cfg.d_safe
            r_near_peer = (
                r_cfg.w_near_peer * ((peer_thresh - max(0.0, min_peer_d)) / peer_thresh)
                if min_peer_d < peer_thresh
                else 0.0
            )

            p_j = self.positions[j]
            d_wall = min(
                p_j[0] - self.bounds[0],
                self.bounds[1] - p_j[0],
                p_j[1] - self.bounds[2],
                self.bounds[3] - p_j[1],
            )
            r_bound = r_cfg.w_boundary * ((15.0 - max(0.0, d_wall)) / 15.0) if d_wall < 15.0 else 0.0

            individual_rewards[j] = float(
                r_prog + r_arr + r_energy + r_smooth + r_time + r_near_obs + r_near_peer + r_bound
            )

            comp_sums["progress"] += r_prog
            comp_sums["arrival"] += r_arr
            comp_sums["energy"] += r_energy
            comp_sums["smoothness"] += r_smooth
            comp_sums["time"] += r_time
            comp_sums["near_obstacle"] += r_near_obs
            comp_sums["near_peer"] += r_near_peer
            comp_sums["boundary"] += r_bound

        # Fleet-level terms
        all_arrived_now = all(self.arrived_flags[j] for j in range(self.num_uavs))
        r_fleet = 0.0
        if all_arrived_now and not self._fleet_bonus_awarded:
            r_fleet = r_cfg.w_fleet_arrival
            self._fleet_bonus_awarded = True

        r_obs_col = r_cfg.w_obstacle_collision * float(safety_stats["actual_obstacle_collisions"])
        r_peer_col = r_cfg.w_peer_collision * float(safety_stats["actual_peer_collisions"])
        r_interv = r_cfg.w_intervention * float(min(self.num_uavs, interventions))

        comp_sums["fleet_arrival"] = r_fleet
        comp_sums["obstacle_collision"] = r_obs_col
        comp_sums["peer_collision"] = r_peer_col
        comp_sums["intervention"] = r_interv

        team_reward = float(r_fleet + r_obs_col + r_peer_col + r_interv)
        if r_cfg.reward_sharing == "team":
            reward = float(sum(individual_rewards.values()) + team_reward)
        else:
            # Hybrid individual + weighted team shaping
            reward = float(sum(individual_rewards.values()) + team_reward)

        self._prev_d_stations = {
            j: float(np.linalg.norm(self.positions[j] - self.stations[j])) for j in range(self.num_uavs)
        }

        terminated = False
        if p_cfg.terminate_on_arrival and all_arrived_now:
            terminated = True
        if p_cfg.terminate_on_collision and safety_stats["actual_collisions"] > 0:
            terminated = True

        truncated = self.current_step >= self.episode_length
        done = terminated or truncated

        final_arrived = {
            j: float(np.linalg.norm(self.positions[j] - self.stations[j])) <= p_cfg.reach_tolerance
            for j in range(self.num_uavs)
        }
        fleet_mission_success = all(final_arrived.values())

        info = {
            "step_energy": step_prop_energy,
            "propulsion_energy": step_prop_energy,
            "per_uav_prop_energy": per_uav_prop_energy,
            "per_uav_smoothness": per_uav_smoothness,
            "uavs_on_station": sum(1 for v in final_arrived.values() if v),
            "all_arrived": all_arrived_now,
            "fleet_mission_success": fleet_mission_success,
            "arrival_rate": float(sum(1 for a in self.first_arrival_steps.values() if a is not None) / self.num_uavs * 100.0),
            "final_arrival_rate": float(sum(1 for v in final_arrived.values() if v) / self.num_uavs * 100.0),
            "first_arrival_steps": dict(self.first_arrival_steps),
            "arrival_steps": dict(self.first_arrival_steps),
            "arrival_times": dict(self.arrival_times),
            "arrived_flags": dict(self.arrived_flags),
            "final_arrived": final_arrived,
            "station_held": dict(self.station_held),
            "energy_to_goal": dict(self.energy_to_goal),
            "fleet_energy_to_goal": float(sum(self.energy_to_goal.values())),
            "path_length_to_goal": dict(self.path_length_to_goal),
            "fleet_path_length_to_goal": float(sum(self.path_length_to_goal.values())),
            "service_energy": dict(self.service_energy),
            "fleet_service_energy": float(sum(self.service_energy.values())),
            "safety_interventions": interventions,
            "proposed_collisions": safety_stats["proposed_collisions"],
            "proposed_obstacle_collisions": safety_stats["proposed_obstacle_collisions"],
            "proposed_peer_collisions": safety_stats["proposed_peer_collisions"],
            "actual_collisions": safety_stats["actual_collisions"],
            "actual_obstacle_collisions": safety_stats["actual_obstacle_collisions"],
            "actual_peer_collisions": safety_stats["actual_peer_collisions"],
            "min_obstacle_clearance": safety_stats["min_obstacle_clearance"],
            "min_inter_uav_separation": safety_stats["min_inter_uav_separation"],
            "goal_distances": {j: float(np.linalg.norm(self.positions[j] - self.stations[j])) for j in range(self.num_uavs)},
            "fleet_mean_goal_error": float(np.mean([np.linalg.norm(self.positions[j] - self.stations[j]) for j in range(self.num_uavs)])),
            "terminated": terminated,
            "truncated": truncated,
            "individual_rewards": individual_rewards,
            "team_reward": team_reward,
            "reward_components": comp_sums,
        }
        return self._get_observations(), self._get_global_state(), reward, done, info

    def _get_observations(self) -> Dict[int, np.ndarray]:
        rem_time = max(0.0, float(self.episode_length - self.current_step)) / max(1.0, float(self.episode_length))
        peer_alive = {j: not self.collided_uavs.get(j, False) for j in range(self.num_uavs)}
        return {
            j: build_navigation_uav_obs(
                spec=self.obs_spec,
                uav_id=j,
                positions=self.positions,
                velocities=self.velocities,
                goal_pos=self.stations[j],
                obstacles=self.active_obstacles,
                arrived=self.arrived_flags.get(j, False),
                remaining_time_frac=rem_time,
                peer_alive=peer_alive,
            )
            for j in range(self.num_uavs)
        }

    def _get_global_state(self) -> np.ndarray:
        rem_time = max(0.0, float(self.episode_length - self.current_step)) / max(1.0, float(self.episode_length))
        return build_navigation_global_state(
            spec=self.obs_spec,
            positions=self.positions,
            velocities=self.velocities,
            goals=self.stations,
            obstacles=self.active_obstacles,
            arrived_map=self.arrived_flags,
            collided_map=self.collided_uavs,
            remaining_time_frac=rem_time,
            coarse_map_vec=self._coarse_map_vec,
        )
