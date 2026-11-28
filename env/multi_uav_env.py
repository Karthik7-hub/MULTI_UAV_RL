"""Navigation-Only Gymnasium Multi-Agent Environment for 3D Multi-UAV Path Planning.

Standardized Physics & Architecture:
- Airspace: 200 x 200 x 100 m
- Multi-UAV: 4 synchronized UAVs (plus explicit Stage-1 1-UAV diagnostic mode)
- Speed & Acceleration limits: v_max = 5.0 m/s, a_max = 2.0 m/s^2, delta_t = 0.5 s
- Normalized continuous 3D actions in [-1, 1]^3 mapped via physical kinematics
- True absorbing arrival state at reach_tolerance = 2.0 m (stop_on_arrival=True)
- Validated, reproducible start/goal initialization across ALL scenario & curriculum modes
  (fixes the ring-in-building curriculum spawn bug completely)
- Continuous 3D SafetyFilter + independent post-filter final collision verification
- Supports both `reward_profile='minimal'` and `reward_profile='shaped'`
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

        # Standardized normalized continuous 3D movement actions in [-1.0, 1.0]^3
        self.action_spaces = {
            j: spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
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
        margin = self.cfg.physics.obstacle_margin
        for pos in self.stations.values():
            if not is_point_valid_3d(pos, self.active_obstacles, bounds=self.bounds, margin=margin):
                return False
        return True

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
        z_range: Tuple[float, float] = (20.0, 75.0),
    ) -> np.ndarray:
        x0, x1, y0, y1, z0, z1 = self.bounds
        cand = np.array([
            np.clip(candidate[0], x0 + 6.0, x1 - 6.0),
            np.clip(candidate[1], y0 + 6.0, y1 - 6.0),
            np.clip(candidate[2], z0 + 6.0, z1 - 6.0),
        ], dtype=np.float32)
        if self._is_valid_spawn(cand, existing, obs_margin, min_sep):
            return cand

        for radius in (6.0, 12.0, 20.0, 30.0, 42.0):
            for angle in np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False):
                for dz in (0.0, 12.0, -12.0, 24.0):
                    probe = np.array([
                        np.clip(cand[0] + radius * np.cos(angle), x0 + 8.0, x1 - 8.0),
                        np.clip(cand[1] + radius * np.sin(angle), y0 + 8.0, y1 - 8.0),
                        np.clip(cand[2] + dz, z0 + 8.0, z1 - 8.0),
                    ], dtype=np.float32)
                    if self._is_valid_spawn(probe, existing, obs_margin, min_sep):
                        return probe

        for _ in range(500):
            probe = np.array([
                float(rng.uniform(x0 + 15.0, x1 - 15.0)),
                float(rng.uniform(y0 + 15.0, y1 - 15.0)),
                float(rng.uniform(max(z0 + 10.0, z_range[0]), min(z1 - 10.0, z_range[1]))),
            ], dtype=np.float32)
            if self._is_valid_spawn(probe, existing, obs_margin, min_sep):
                return probe

        raise RuntimeError(
            f"Unable to sample collision-free spawn/goal position inside bounds={self.bounds} "
            f"with obs_margin={obs_margin} and min_sep={min_sep}."
        )

    @staticmethod
    def _generate_unseen_obstacles(
        bounds: Tuple[float, float, float, float, float, float],
        rng: np.random.RandomState,
        num_obstacles: int = 8,
    ) -> List[Any]:
        x0, x1, y0, y1, z0, z1 = bounds
        obs_list: List[Any] = []
        for _ in range(num_obstacles):
            if rng.rand() < 0.75:
                cx = float(rng.uniform(x0 + 35.0, x1 - 35.0))
                cy = float(rng.uniform(y0 + 35.0, y1 - 35.0))
                r = float(rng.uniform(8.0, 14.0))
                h = float(rng.uniform(45.0, min(90.0, z1 - 5.0)))
                obs_list.append((round(cx, 2), round(cy, 2), round(r, 2), round(h, 2)))
            else:
                cx = float(rng.uniform(x0 + 35.0, x1 - 35.0))
                cy = float(rng.uniform(y0 + 35.0, y1 - 35.0))
                cz = float(rng.uniform(z0 + 25.0, z1 - 25.0))
                r = float(rng.uniform(10.0, 15.0))
                obs_list.append({"type": "sphere", "cx": round(cx, 2), "cy": round(cy, 2), "cz": round(cz, 2), "radius": round(r, 2)})
        return obs_list

    def _select_obstacles_for_mode(self, scenario_mode: str, obstacles_override: Optional[List[Any]]) -> List[Any]:
        if obstacles_override is not None:
            return [dict(o) if isinstance(o, dict) else tuple(o) for o in obstacles_override]
        if scenario_mode == "obstacle_free":
            return []
        if scenario_mode == "single_obstacle":
            return list(ENV_PRESETS["single_obstacle"])
        if scenario_mode == "sparse":
            return list(ENV_PRESETS["benchmark"])
        if scenario_mode in ("eight_obstacles", "moderate"):
            return list(ENV_PRESETS["eight_obstacles"])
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

        spawn_margin = (self.cfg.physics.d_safe / 2.0) + self.cfg.physics.obstacle_margin
        min_sep = max(self.cfg.physics.d_safe + 1.5, 6.5)

        self.positions: Dict[int, np.ndarray] = {}
        self.velocities: Dict[int, np.ndarray] = {}
        raw_starts: Dict[int, np.ndarray] = {}
        raw_goals: Dict[int, np.ndarray] = {}

        if start_positions is not None and goal_positions is not None:
            for j in range(self.num_uavs):
                raw_starts[j] = np.asarray(start_positions[j], dtype=np.float32)
                raw_goals[j] = np.asarray(goal_positions[j], dtype=np.float32)
        elif scenario_mode == "single_obstacle":
            z_alt = float(np.clip(cz, z0 + 15.0, z1 - 15.0))
            if self.num_uavs == 1:
                raw_starts[0] = np.array([50.0, 100.0, z_alt], dtype=np.float32)
                raw_goals[0] = np.array([150.0, 100.0, z_alt], dtype=np.float32)
            else:
                pairs = [
                    ([45.0, 88.0, z_alt], [155.0, 112.0, z_alt]),
                    ([45.0, 112.0, z_alt], [155.0, 88.0, z_alt]),
                    ([155.0, 88.0, z_alt], [45.0, 112.0, z_alt]),
                    ([155.0, 112.0, z_alt], [45.0, 88.0, z_alt]),
                ]
                for j in range(4):
                    raw_starts[j] = np.array(pairs[j][0], dtype=np.float32)
                    raw_goals[j] = np.array(pairs[j][1], dtype=np.float32)
        elif scenario_mode in ("nav_general", "cluttered", "unseen", "sparse", "eight_obstacles", "moderate", "dense", "obstacle_free"):
            for j in range(self.num_uavs):
                raw_starts[j] = np.array([
                    float(self.rng.uniform(x0 + 25.0, x1 - 25.0)),
                    float(self.rng.uniform(y0 + 25.0, y1 - 25.0)),
                    float(self.rng.uniform(max(z0 + 15.0, 20.0), min(z1 - 15.0, 70.0))),
                ], dtype=np.float32)
                raw_goals[j] = np.array([
                    float(self.rng.uniform(x0 + 25.0, x1 - 25.0)),
                    float(self.rng.uniform(y0 + 25.0, y1 - 25.0)),
                    float(self.rng.uniform(max(z0 + 15.0, 20.0), min(z1 - 15.0, 70.0))),
                ], dtype=np.float32)
        elif scenario_mode == "crossing" and self.num_uavs == 4:
            pad_x = 0.22 * (x1 - x0)
            pad_y = 0.22 * (y1 - y0)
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
                raw_starts[j] = np.array([x0 + 28.0, cy + y_offsets[j], z_alt], dtype=np.float32)
                raw_goals[j] = np.array([x1 - 28.0, cy + y_offsets[j], z_alt], dtype=np.float32)
        elif scenario_mode == "opposing" and self.num_uavs == 4:
            z_alt = float(np.clip(cz, z0 + 15.0, z1 - 15.0))
            raw_starts = {
                0: np.array([x0 + 28.0, cy - 10.0, z_alt], dtype=np.float32),
                1: np.array([x1 - 28.0, cy - 10.0, z_alt], dtype=np.float32),
                2: np.array([x0 + 28.0, cy + 10.0, z_alt], dtype=np.float32),
                3: np.array([x1 - 28.0, cy + 10.0, z_alt], dtype=np.float32),
            }
            raw_goals = {
                0: np.array([x1 - 28.0, cy - 10.0, z_alt], dtype=np.float32),
                1: np.array([x0 + 28.0, cy - 10.0, z_alt], dtype=np.float32),
                2: np.array([x1 - 28.0, cy + 10.0, z_alt], dtype=np.float32),
                3: np.array([x0 + 28.0, cy + 10.0, z_alt], dtype=np.float32),
            }
        elif scenario_mode == "bottleneck" and self.num_uavs == 4:
            z_alt = float(np.clip(cz, z0 + 15.0, z1 - 15.0))
            raw_starts = {
                0: np.array([x0 + 30.0, cy - 30.0, z_alt], dtype=np.float32),
                1: np.array([x0 + 30.0, cy + 30.0, z_alt], dtype=np.float32),
                2: np.array([x1 - 30.0, cy - 30.0, z_alt], dtype=np.float32),
                3: np.array([x1 - 30.0, cy + 30.0, z_alt], dtype=np.float32),
            }
            raw_goals = {
                0: np.array([x1 - 30.0, cy + 10.0, z_alt], dtype=np.float32),
                1: np.array([x1 - 30.0, cy - 10.0, z_alt], dtype=np.float32),
                2: np.array([x0 + 30.0, cy + 10.0, z_alt], dtype=np.float32),
                3: np.array([x0 + 30.0, cy - 10.0, z_alt], dtype=np.float32),
            }
        else:
            # Nominal symmetric start ring OUTSIDE building ring (no radius shrinking across obstacles)
            rot = float(self.rng.uniform(0.0, 2.0 * np.pi)) if scenario_mode == "randomized" else 0.0
            for j in range(self.num_uavs):
                angle = j * (2.0 * np.pi / max(1, self.num_uavs)) + rot
                if scenario_mode == "randomized":
                    angle_offset = float(self.rng.uniform(-0.12, 0.12))
                    rad_offset = float(self.rng.uniform(-6.0, 6.0))
                    z_offset = float(self.rng.uniform(-15.0, 15.0))
                    raw_starts[j] = np.array([
                        cx + (nominal_start_radius + rad_offset) * np.cos(angle + angle_offset),
                        cy + (nominal_start_radius + rad_offset) * np.sin(angle + angle_offset),
                        float(np.clip(cz + z_offset, max(z0 + 15.0, 20.0), min(z1 - 15.0, 75.0))),
                    ], dtype=np.float32)
                else:
                    raw_starts[j] = np.array([
                        cx + nominal_start_radius * np.cos(angle),
                        cy + nominal_start_radius * np.sin(angle),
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
            if start_positions is None and float(np.linalg.norm(gp - sp)) < 30.0:
                for _ in range(120):
                    cand = np.array([
                        float(self.rng.uniform(x0 + 25.0, x1 - 25.0)),
                        float(self.rng.uniform(y0 + 25.0, y1 - 25.0)),
                        float(self.rng.uniform(max(z0 + 15.0, 20.0), min(z1 - 15.0, 70.0))),
                    ], dtype=np.float32)
                    if float(np.linalg.norm(cand - sp)) >= 30.0 and self._is_valid_spawn(cand, accepted_goals, spawn_margin, min_sep):
                        gp = cand
                        break
            self.stations[j] = gp
            accepted_goals.append(gp)
            self.velocities[j] = np.zeros(3, dtype=np.float32)

        # Post-spawn invariant assertion
        for j in range(self.num_uavs):
            assert is_point_valid_3d(self.positions[j], self.active_obstacles, bounds=self.bounds, margin=spawn_margin), (
                f"Invalid UAV {j} spawn {self.positions[j]} inside obstacle/margin."
            )
            assert is_point_valid_3d(self.stations[j], self.active_obstacles, bounds=self.bounds, margin=spawn_margin), (
                f"Invalid UAV {j} goal {self.stations[j]} inside obstacle/margin."
            )

        self.start_positions = {j: np.copy(self.positions[j]) for j in range(self.num_uavs)}
        self._prev_d_stations = {j: float(np.linalg.norm(self.positions[j] - self.stations[j])) for j in range(self.num_uavs)}
        self._prev_velocities = {j: np.zeros(3, dtype=np.float32) for j in range(self.num_uavs)}

        self.first_arrival_steps: Dict[int, Optional[int]] = {j: None for j in range(self.num_uavs)}
        self.arrival_steps = self.first_arrival_steps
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
        """Executes one synchronized multi-UAV navigation step with velocity + acceleration limits."""
        self.current_step += 1
        p_cfg = self.cfg.physics
        r_cfg = self.cfg.rewards
        prev_velocities = {j: np.copy(self.velocities[j]) for j in range(self.num_uavs)}
        was_arrived = {j: bool(self.arrived_flags[j]) for j in range(self.num_uavs)}
        max_dv = float(p_cfg.a_max * p_cfg.delta_t)

        # 1. Normalized action [-1, 1]^3 -> bounded velocity + acceleration integration
        proposed_pos: Dict[int, np.ndarray] = {}
        for j in range(self.num_uavs):
            if p_cfg.stop_on_arrival and was_arrived[j]:
                # True absorbing arrival state: freeze arrived UAV cleanly at destination
                proposed_pos[j] = np.copy(self.positions[j])
                continue

            raw_a = self._extract_move_action(actions[j])
            a_clipped = np.clip(raw_a, -1.0, 1.0).astype(np.float32)
            a_norm = float(np.linalg.norm(a_clipped))
            if a_norm > 1.0 and a_norm > 1e-8:
                a_clipped = a_clipped / a_norm

            v_des = a_clipped * float(p_cfg.v_max)
            dv = v_des - prev_velocities[j]
            dv_norm = float(np.linalg.norm(dv))
            if dv_norm > max_dv and dv_norm > 1e-8:
                v_cmd = prev_velocities[j] + dv * (max_dv / dv_norm)
            else:
                v_cmd = v_des

            v_norm = float(np.linalg.norm(v_cmd))
            if v_norm > p_cfg.v_max and v_norm > 1e-8:
                v_cmd = v_cmd * (p_cfg.v_max / v_norm)

            proposed_pos[j] = (self.positions[j] + v_cmd * p_cfg.delta_t).astype(np.float32)

        # 2. Continuous safety filter & independent post-filter collision verification
        enable_filter = bool(getattr(p_cfg, "enable_safety_filter", True))
        safe_pos, interventions = self.safety.filter_trajectories(
            proposed_pos, self.positions, enable_filter=enable_filter
        )
        safety_stats = self.safety.last_stats
        self.episode_proposed_collisions += safety_stats["proposed_collisions"]
        self.episode_interventions += safety_stats["interventions"]
        self.episode_actual_collisions += safety_stats["actual_collisions"]

        # 3. Simultaneous state transition, absorbing arrival update, energy & smoothness
        step_prop_energy = 0.0
        per_uav_prop_energy: Dict[int, float] = {}
        per_uav_smoothness: Dict[int, float] = {}
        newly_arrived: Dict[int, bool] = {}

        for j in range(self.num_uavs):
            if p_cfg.stop_on_arrival and was_arrived[j]:
                self.velocities[j] = np.zeros(3, dtype=np.float32)
                actual_disp = np.zeros(3, dtype=np.float32)
                disp_dist = 0.0
            else:
                actual_disp = (safe_pos[j] - self.positions[j]).astype(np.float32)
                disp_dist = float(np.linalg.norm(actual_disp))
                self.total_path_length[j] += disp_dist
                self.positions[j] = safe_pos[j]
                self.velocities[j] = actual_disp / max(1e-6, p_cfg.delta_t)

            speed = float(np.linalg.norm(self.velocities[j]))
            dv_norm = float(np.linalg.norm(self.velocities[j] - prev_velocities[j])) / max(1e-6, p_cfg.v_max)
            per_uav_smoothness[j] = dv_norm
            if not was_arrived[j]:
                self.cumulative_jerk_sum[j] += dv_norm

            uav_e = self.aero.energy(speed, p_cfg.delta_t)
            per_uav_prop_energy[j] = uav_e
            step_prop_energy += uav_e
            self.cumulative_prop_energy[j] += uav_e

            curr_d = float(np.linalg.norm(self.positions[j] - self.stations[j]))
            if not was_arrived[j]:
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
                if p_cfg.stop_on_arrival:
                    self.velocities[j] = np.zeros(3, dtype=np.float32)
            else:
                newly_arrived[j] = False
                if self.first_arrival_steps[j] is not None:
                    self.station_held[j] = False
                    if not p_cfg.stop_on_arrival:
                        self.arrived_flags[j] = False

        if safety_stats["actual_collisions"] > 0:
            norm_obs = normalize_obstacles(self.active_obstacles)
            for j in range(self.num_uavs):
                if compute_min_obstacle_clearance_3d(self.positions[j], norm_obs, margin=0.0, default_if_empty=50.0) < 0.0:
                    self.collided_uavs[j] = True
                for k in range(j + 1, self.num_uavs):
                    if float(np.linalg.norm(self.positions[j] - self.positions[k])) < p_cfg.d_safe - 1e-3:
                        self.collided_uavs[j] = True
                        self.collided_uavs[k] = True

        # 4. Navigation-only reward ('minimal' first-principles or 'shaped')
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
            "path_progress": 0.0,
            "deviation": 0.0,
        }

        is_shaped = str(r_cfg.reward_profile).lower() == "shaped"

        for j in range(self.num_uavs):
            if was_arrived[j] and p_cfg.stop_on_arrival:
                # Absorbing goal state yields identically zero step shaping
                individual_rewards[j] = 0.0
                continue

            curr_d = float(np.linalg.norm(self.positions[j] - self.stations[j]))
            r_prog = r_cfg.w_progress * (self._prev_d_stations[j] - curr_d)
            r_arr = r_cfg.w_arrival if newly_arrived[j] else 0.0
            r_time = r_cfg.w_time if not self.arrived_flags[j] else 0.0

            r_energy = r_cfg.w_energy * per_uav_prop_energy[j] if is_shaped else 0.0
            r_smooth = r_cfg.w_smoothness * per_uav_smoothness[j] if is_shaped else 0.0

            r_near_obs = 0.0
            r_near_peer = 0.0
            r_bound = 0.0
            if is_shaped:
                min_c_j = compute_min_obstacle_clearance_3d(self.positions[j], norm_obs, margin=0.0, default_if_empty=50.0)
                if min_c_j < 8.0:
                    r_near_obs = r_cfg.w_near_obstacle * ((8.0 - max(0.0, min_c_j)) / 8.0)

                min_peer_d = min(
                    [float(np.linalg.norm(self.positions[j] - self.positions[k])) for k in range(self.num_uavs) if k != j],
                    default=100.0,
                )
                peer_thresh = 1.5 * p_cfg.d_safe
                if min_peer_d < peer_thresh:
                    r_near_peer = r_cfg.w_near_peer * ((peer_thresh - max(0.0, min_peer_d)) / peer_thresh)

                p_j = self.positions[j]
                d_wall = min(
                    p_j[0] - self.bounds[0],
                    self.bounds[1] - p_j[0],
                    p_j[1] - self.bounds[2],
                    self.bounds[3] - p_j[1],
                )
                if d_wall < 12.0:
                    r_bound = r_cfg.w_boundary * ((12.0 - max(0.0, d_wall)) / 12.0)

            individual_rewards[j] = float(
                r_prog + r_arr + r_time + r_energy + r_smooth + r_near_obs + r_near_peer + r_bound
            )
            comp_sums["progress"] += r_prog
            comp_sums["arrival"] += r_arr
            comp_sums["time"] += r_time
            comp_sums["energy"] += r_energy
            comp_sums["smoothness"] += r_smooth
            comp_sums["near_obstacle"] += r_near_obs
            comp_sums["near_peer"] += r_near_peer
            comp_sums["boundary"] += r_bound

        all_arrived_now = all(self.arrived_flags[j] for j in range(self.num_uavs))
        r_fleet = 0.0
        if all_arrived_now and not self._fleet_bonus_awarded:
            r_fleet = r_cfg.w_fleet_arrival
            self._fleet_bonus_awarded = True

        r_obs_col = r_cfg.w_obstacle_collision * float(safety_stats["actual_obstacle_collisions"])
        r_peer_col = r_cfg.w_peer_collision * float(safety_stats["actual_peer_collisions"])
        r_interv = (
            r_cfg.w_intervention * float(min(self.num_uavs, interventions))
            if is_shaped
            else 0.0
        )

        comp_sums["fleet_arrival"] = r_fleet
        comp_sums["obstacle_collision"] = r_obs_col
        comp_sums["peer_collision"] = r_peer_col
        comp_sums["intervention"] = r_interv

        team_reward = float(r_fleet + r_obs_col + r_peer_col + r_interv)
        reward = float(sum(individual_rewards.values()) + team_reward)

        # Distribute team terms fairly to individual rewards for independent baselines (IPPO)
        team_per_uav = team_reward / max(1, self.num_uavs)
        for j in range(self.num_uavs):
            if not (was_arrived[j] and p_cfg.stop_on_arrival):
                individual_rewards[j] += team_per_uav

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
            "was_arrived": was_arrived,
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
            "safety_filter_verified": safety_stats["safety_filter_verified"],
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
