"""Navigation-Only Gymnasium Multi-Agent Environment for 3D Multi-UAV Path Planning.

Standardized Physics & Architecture:
- Airspace: 200 x 200 x 100 m
- Multi-UAV: 4 synchronized UAVs (plus explicit Stage-1 1-UAV diagnostic mode)
- Speed & Acceleration limits: v_max = 5.0 m/s, a_max = 2.0 m/s^2, delta_t = 0.5 s
- Normalized continuous 3D actions in [-1, 1]^3 mapped via physical kinematics
- Physically feasible arrival deceleration & consistent absorbing stationary state
  (no instantaneous unphysical zeroing violating a_max = 2.0 m/s^2)
- Validated, reproducible start/goal initialization across ALL scenario & curriculum modes
- Continuous 3D SafetyFilter + independent post-filter collision, clearance, and
  executed speed/acceleration verification
- Single-pass precompiled obstacle/geometry scans reused across step, obs, and critic state
"""

import math
from typing import Any, Dict, List, Optional, Tuple
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from config import ENV_PRESETS, MasterConfig
from env.aerodynamics import AerodynamicsModel
from env.geometry import (
    ObstacleTable,
    compile_obstacle_table,
    is_point_valid_3d,
    nearest_and_sensed_obstacles_3d,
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

    def __init__(
        self,
        cfg: Optional[MasterConfig] = None,
        has_path_context: bool = False,
        lightweight_telemetry: bool = False,
        build_state: bool = True,
    ):
        super().__init__()
        self.cfg = cfg or MasterConfig()
        self.num_uavs = int(self.cfg.physics.num_uavs)
        self.lightweight_telemetry = bool(lightweight_telemetry)
        self.build_state = bool(build_state)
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
        self._obs_table: ObstacleTable = compile_obstacle_table(self.active_obstacles)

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
            obstacles=self._obs_table,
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
            self._obs_table, self.bounds, self.obs_spec.coarse_map_shape, self.cfg.physics.obstacle_margin
        )
        self._last_obs_scans: Dict[int, Tuple[float, float, float, float, Any]] = {}
        self.reset(seed=42)

    def verify_station_feasibility(self) -> bool:
        margin = self.cfg.physics.obstacle_margin
        for pos in self.stations.values():
            if not is_point_valid_3d(pos, self._obs_table, bounds=self.bounds, margin=margin):
                return False
        return True

    def _is_valid_spawn(self, p: np.ndarray, existing: List[np.ndarray], obs_margin: float, min_sep: float) -> bool:
        if not is_point_valid_3d(p, self._obs_table, bounds=self.bounds, margin=obs_margin):
            return False
        px, py, pz = float(p[0]), float(p[1]), float(p[2])
        min_sep_sq = min_sep * min_sep
        for other in existing:
            dx = px - float(other[0])
            dy = py - float(other[1])
            dz = pz - float(other[2])
            if (dx * dx + dy * dy + dz * dz) < min_sep_sq:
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
                ca = math.cos(float(angle))
                sa = math.sin(float(angle))
                for dz in (0.0, 12.0, -12.0, 24.0):
                    probe = np.array([
                        min(max(cand[0] + radius * ca, x0 + 8.0), x1 - 8.0),
                        min(max(cand[1] + radius * sa, y0 + 8.0), y1 - 8.0),
                        min(max(cand[2] + dz, z0 + 8.0), z1 - 8.0),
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
        mode = str(scenario_mode).lower().strip()
        if mode == "obstacle_free":
            return []
        if mode == "single_obstacle":
            return list(ENV_PRESETS["single_obstacle"])
        if mode == "sparse":
            return list(ENV_PRESETS["benchmark"])
        if mode in ("eight_obstacles", "moderate"):
            return list(ENV_PRESETS["eight_obstacles"])
        if mode == "dense":
            return list(ENV_PRESETS["metropolis"])
        if mode == "chokepoint":
            return list(ENV_PRESETS["chokepoint"])
        if mode == "canyon":
            return list(ENV_PRESETS["canyon"])
        if mode == "spheres":
            return list(ENV_PRESETS["spheres"])
        if mode == "random_clutter":
            return self._generate_unseen_obstacles(self.bounds, self.rng, num_obstacles=8)
        if mode == "heldout_archipelago":
            return [dict(o) for o in ENV_PRESETS["heldout_archipelago"]]
        if mode == "heldout_gauntlet":
            return [dict(o) for o in ENV_PRESETS["heldout_gauntlet"]]
        if mode in ("unseen", "heldout"):
            # Held-out test topologies strictly separate from training presets/stages
            ho_rng = np.random.RandomState(int(self.last_seed) + 700003)
            choice = int(ho_rng.randint(0, 3))
            if choice == 0:
                return [dict(o) for o in ENV_PRESETS["heldout_archipelago"]]
            if choice == 1:
                return [dict(o) for o in ENV_PRESETS["heldout_gauntlet"]]
            return self._generate_unseen_obstacles(self.bounds, ho_rng, num_obstacles=10)
        return list(self.cfg.airspace.obstacles)

    def _reset_world(
        self,
        seed: Optional[int] = None,
        scenario_mode: str = "default",
        curriculum_ratio: float = 1.0,
        start_positions: Optional[Dict[int, np.ndarray]] = None,
        goal_positions: Optional[Dict[int, np.ndarray]] = None,
        obstacles: Optional[List[Any]] = None,
    ) -> None:
        self.rng = np.random.RandomState(seed if seed is not None else 42)
        self.current_step = 0
        self.last_scenario_mode = str(scenario_mode)
        self.last_seed = int(seed if seed is not None else 42)

        new_obs = self._select_obstacles_for_mode(scenario_mode, obstacles)
        self.active_obstacles = new_obs
        self._obs_table = compile_obstacle_table(self.active_obstacles)
        self.safety = SafetyFilter(
            obstacles=self._obs_table,
            d_safe=self.cfg.physics.d_safe,
            obstacle_margin=self.cfg.physics.obstacle_margin,
            bounds=self.bounds,
        )
        self._coarse_map_vec = compute_coarse_obstacle_grid(
            self._obs_table, self.bounds, self.obs_spec.coarse_map_shape, self.cfg.physics.obstacle_margin
        )

        cx, cy, cz = self.cfg.airspace.mission_center
        x0, x1, y0, y1, z0, z1 = self.bounds
        nominal_start_radius = self.cfg.physics.start_radius
        station_radius = self.cfg.physics.station_radius

        spawn_margin = (self.cfg.physics.d_safe / 2.0) + self.cfg.physics.obstacle_margin
        min_sep = max(self.cfg.physics.d_safe + 1.5, 6.5)

        self.positions = {}
        self.velocities = {}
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
        elif scenario_mode in ("nav_general", "cluttered", "unseen", "heldout", "heldout_archipelago", "heldout_gauntlet", "random_clutter", "sparse", "eight_obstacles", "moderate", "dense", "chokepoint", "canyon", "spheres", "obstacle_free"):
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
            z_alt = float(np.clip(cz + float(self.rng.uniform(-10.0, 10.0)), z0 + 15.0, z1 - 15.0))
            rot = float(self.rng.uniform(-0.35, 0.35))
            base_s = [[x0 + pad_x, y0 + pad_y], [x1 - pad_x, y0 + pad_y], [x1 - pad_x, y1 - pad_y], [x0 + pad_x, y1 - pad_y]]
            base_g = [[x1 - pad_x, y1 - pad_y], [x0 + pad_x, y1 - pad_y], [x0 + pad_x, y0 + pad_y], [x1 - pad_x, y0 + pad_y]]
            cr, sr = math.cos(rot), math.sin(rot)
            for j in range(4):
                sx, sy = base_s[j][0] - cx, base_s[j][1] - cy
                gx, gy = base_g[j][0] - cx, base_g[j][1] - cy
                dz_j = float(self.rng.uniform(-4.0, 4.0))
                raw_starts[j] = np.array([cx + cr * sx - sr * sy, cy + sr * sx + cr * sy, np.clip(z_alt + dz_j, z0 + 15.0, z1 - 15.0)], dtype=np.float32)
                raw_goals[j] = np.array([cx + cr * gx - sr * gy, cy + sr * gx + cr * gy, np.clip(z_alt - dz_j, z0 + 15.0, z1 - 15.0)], dtype=np.float32)
        elif scenario_mode == "corridor" and self.num_uavs == 4:
            z_alt = float(np.clip(cz + float(self.rng.uniform(-10.0, 10.0)), z0 + 15.0, z1 - 15.0))
            dy_shift = float(self.rng.uniform(-12.0, 12.0))
            flip = -1.0 if self.rng.rand() < 0.5 else 1.0
            y_offsets = [-18.0, -6.0, 6.0, 18.0]
            for j in range(4):
                sx = (x0 + 28.0) if flip > 0 else (x1 - 28.0)
                gx = (x1 - 28.0) if flip > 0 else (x0 + 28.0)
                raw_starts[j] = np.array([sx, cy + dy_shift + y_offsets[j], z_alt], dtype=np.float32)
                raw_goals[j] = np.array([gx, cy + dy_shift + y_offsets[j], z_alt], dtype=np.float32)
        elif scenario_mode == "opposing" and self.num_uavs == 4:
            z_alt = float(np.clip(cz + float(self.rng.uniform(-10.0, 10.0)), z0 + 15.0, z1 - 15.0))
            lat = float(self.rng.uniform(8.0, 16.0))
            swap_axes = bool(self.rng.rand() < 0.5)
            raw_pairs = [
                ([x0 + 28.0, cy - lat, z_alt], [x1 - 28.0, cy - lat, z_alt]),
                ([x1 - 28.0, cy - lat, z_alt], [x0 + 28.0, cy - lat, z_alt]),
                ([x0 + 28.0, cy + lat, z_alt], [x1 - 28.0, cy + lat, z_alt]),
                ([x1 - 28.0, cy + lat, z_alt], [x0 + 28.0, cy + lat, z_alt]),
            ]
            for j, (s_xy, g_xy) in enumerate(raw_pairs):
                if swap_axes:
                    s_xy = [cx + (s_xy[1] - cy), cy + (s_xy[0] - cx), s_xy[2]]
                    g_xy = [cx + (g_xy[1] - cy), cy + (g_xy[0] - cx), g_xy[2]]
                raw_starts[j] = np.array(s_xy, dtype=np.float32)
                raw_goals[j] = np.array(g_xy, dtype=np.float32)
        elif scenario_mode == "bottleneck" and self.num_uavs == 4:
            z_alt = float(np.clip(cz + float(self.rng.uniform(-10.0, 10.0)), z0 + 15.0, z1 - 15.0))
            spread = float(self.rng.uniform(22.0, 34.0))
            exit_spread = float(self.rng.uniform(8.0, 14.0))
            raw_starts = {
                0: np.array([x0 + 30.0, cy - spread, z_alt], dtype=np.float32),
                1: np.array([x0 + 30.0, cy + spread, z_alt], dtype=np.float32),
                2: np.array([x1 - 30.0, cy - spread, z_alt], dtype=np.float32),
                3: np.array([x1 - 30.0, cy + spread, z_alt], dtype=np.float32),
            }
            raw_goals = {
                0: np.array([x1 - 30.0, cy + exit_spread, z_alt], dtype=np.float32),
                1: np.array([x1 - 30.0, cy - exit_spread, z_alt], dtype=np.float32),
                2: np.array([x0 + 30.0, cy + exit_spread, z_alt], dtype=np.float32),
                3: np.array([x0 + 30.0, cy - exit_spread, z_alt], dtype=np.float32),
            }
        else:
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

        # Apply curriculum_ratio difficulty modulation when auto-generating missions
        c_ratio = float(np.clip(curriculum_ratio, 0.05, 1.0))
        if start_positions is None and goal_positions is None and c_ratio < 0.999:
            eff_scale = 0.30 + 0.70 * c_ratio
            for j in range(self.num_uavs):
                delta_sg = raw_goals[j] - raw_starts[j]
                chord = float(np.linalg.norm(delta_sg))
                if chord > 30.0:
                    target_chord = max(30.0, chord * eff_scale)
                    raw_goals[j] = (raw_starts[j] + (delta_sg / chord) * target_chord).astype(np.float32)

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
            assert is_point_valid_3d(self.positions[j], self._obs_table, bounds=self.bounds, margin=spawn_margin), (
                f"Invalid UAV {j} spawn {self.positions[j]} inside obstacle/margin."
            )
            assert is_point_valid_3d(self.stations[j], self._obs_table, bounds=self.bounds, margin=spawn_margin), (
                f"Invalid UAV {j} goal {self.stations[j]} inside obstacle/margin."
            )

        self.start_positions = {j: np.copy(self.positions[j]) for j in range(self.num_uavs)}
        self._prev_d_stations = {j: float(np.linalg.norm(self.positions[j] - self.stations[j])) for j in range(self.num_uavs)}
        self._prev_velocities = {j: np.zeros(3, dtype=np.float32) for j in range(self.num_uavs)}

        self.first_arrival_steps = {j: None for j in range(self.num_uavs)}
        self.arrival_steps = self.first_arrival_steps
        self.arrival_times = {j: None for j in range(self.num_uavs)}
        self.arrived_flags = {j: False for j in range(self.num_uavs)}
        self.station_held = {j: False for j in range(self.num_uavs)}
        self.collided_uavs = {j: False for j in range(self.num_uavs)}

        self.energy_to_goal = {j: 0.0 for j in range(self.num_uavs)}
        self.path_length_to_goal = {j: 0.0 for j in range(self.num_uavs)}
        self.service_energy = {j: 0.0 for j in range(self.num_uavs)}
        self.total_path_length = {j: 0.0 for j in range(self.num_uavs)}
        self.cumulative_prop_energy = {j: 0.0 for j in range(self.num_uavs)}
        self.cumulative_jerk_sum = {j: 0.0 for j in range(self.num_uavs)}

        self.episode_proposed_collisions = 0
        self.episode_prevented_collisions = 0
        self.episode_interventions = 0
        self.episode_actual_collisions = 0
        self.episode_physical_collisions = 0
        self.episode_safety_margin_violations = 0
        self.episode_velocity_violations = 0
        self.episode_acceleration_violations = 0
        self.episode_emergency_braking = 0
        self._fleet_bonus_awarded = False
        self._refresh_obs_scans()

    def _refresh_obs_scans(self) -> None:
        sens_r = float(self.cfg.perception.sensing_radius)
        self._last_obs_scans = {
            j: nearest_and_sensed_obstacles_3d(self.positions[j], self._obs_table, sensing_radius=sens_r, margin=0.0)
            for j in range(self.num_uavs)
        }

    def reset(
        self,
        seed: Optional[int] = None,
        scenario_mode: str = "default",
        curriculum_ratio: float = 1.0,
        start_positions: Optional[Dict[int, np.ndarray]] = None,
        goal_positions: Optional[Dict[int, np.ndarray]] = None,
        obstacles: Optional[List[Any]] = None,
    ) -> Tuple[Dict[int, np.ndarray], np.ndarray]:
        self._reset_world(
            seed=seed,
            scenario_mode=scenario_mode,
            curriculum_ratio=curriculum_ratio,
            start_positions=start_positions,
            goal_positions=goal_positions,
            obstacles=obstacles,
        )
        state = self._get_global_state() if self.build_state else np.zeros(self.state_dim, dtype=np.float32)
        return self._get_observations(), state

    @staticmethod
    def _extract_move_action(act: Any) -> np.ndarray:
        if isinstance(act, dict):
            return np.asarray(act["move"], dtype=np.float32)
        return np.asarray(act, dtype=np.float32)

    def _step_physics(self, actions: Dict[int, Any]) -> Tuple[float, bool, Dict[str, Any]]:
        """Executes single physical + safety + reward transition without building obs/state."""
        self.current_step += 1
        p_cfg = self.cfg.physics
        r_cfg = self.cfg.rewards
        dt = float(p_cfg.delta_t)
        v_max = float(p_cfg.v_max)
        a_max = float(p_cfg.a_max)
        max_dv = float(a_max * dt)

        prev_velocities = {j: self.velocities[j].copy() for j in range(self.num_uavs)}
        was_arrived = {j: bool(self.arrived_flags[j]) for j in range(self.num_uavs)}
        is_stopped_mask: Dict[int, bool] = {}

        # 1. Normalized action [-1, 1]^3 -> bounded velocity + physical deceleration on arrival
        proposed_pos: Dict[int, np.ndarray] = {}
        for j in range(self.num_uavs):
            pv = prev_velocities[j]
            pv_speed = float(math.sqrt(float(pv[0] * pv[0] + pv[1] * pv[1] + pv[2] * pv[2])))

            if p_cfg.stop_on_arrival and was_arrived[j]:
                # Physically consistent station capture: immediate freeze ONLY if already
                # slow enough to stop within a_max; otherwise decelerate within a_max!
                if pv_speed <= max_dv + 1e-4:
                    proposed_pos[j] = self.positions[j].copy()
                    is_stopped_mask[j] = True
                else:
                    scale = (pv_speed - max_dv) / pv_speed
                    v_cmd = pv * scale
                    proposed_pos[j] = (self.positions[j] + v_cmd * dt).astype(np.float32)
                    is_stopped_mask[j] = False
                continue

            is_stopped_mask[j] = False
            raw_a = self._extract_move_action(actions[j])
            ax = min(max(float(raw_a[0]), -1.0), 1.0)
            ay = min(max(float(raw_a[1]), -1.0), 1.0)
            az = min(max(float(raw_a[2]), -1.0), 1.0)
            a_norm = math.sqrt(ax * ax + ay * ay + az * az)
            if a_norm > 1.0:
                inv = 1.0 / a_norm
                ax, ay, az = ax * inv, ay * inv, az * inv

            vx_des, vy_des, vz_des = ax * v_max, ay * v_max, az * v_max
            dvx, dvy, dvz = vx_des - float(pv[0]), vy_des - float(pv[1]), vz_des - float(pv[2])
            dv_norm = math.sqrt(dvx * dvx + dvy * dvy + dvz * dvz)
            if dv_norm > max_dv and dv_norm > 1e-8:
                s = max_dv / dv_norm
                vx_cmd = float(pv[0]) + dvx * s
                vy_cmd = float(pv[1]) + dvy * s
                vz_cmd = float(pv[2]) + dvz * s
            else:
                vx_cmd, vy_cmd, vz_cmd = vx_des, vy_des, vz_des

            v_norm = math.sqrt(vx_cmd * vx_cmd + vy_cmd * vy_cmd + vz_cmd * vz_cmd)
            if v_norm > v_max and v_norm > 1e-8:
                s = v_max / v_norm
                vx_cmd, vy_cmd, vz_cmd = vx_cmd * s, vy_cmd * s, vz_cmd * s

            proposed_pos[j] = np.array([
                float(self.positions[j][0]) + vx_cmd * dt,
                float(self.positions[j][1]) + vy_cmd * dt,
                float(self.positions[j][2]) + vz_cmd * dt,
            ], dtype=np.float32)

        # 2. Continuous safety filter & independent post-filter collision/kinematic verification
        enable_filter = bool(getattr(p_cfg, "enable_safety_filter", True))
        safe_pos, interventions = self.safety.filter_trajectories(
            proposed_pos,
            self.positions,
            enable_filter=enable_filter,
            prev_velocities=prev_velocities,
            v_max=v_max,
            a_max=a_max,
            delta_t=dt,
        )
        safety_stats = self.safety.last_stats
        self.episode_proposed_collisions += safety_stats["proposed_collisions"]
        self.episode_prevented_collisions += safety_stats["prevented_collisions"]
        self.episode_interventions += safety_stats["interventions"]
        self.episode_actual_collisions += safety_stats["actual_collisions"]
        self.episode_physical_collisions += safety_stats["physical_collisions"]
        self.episode_safety_margin_violations += safety_stats["safety_margin_violations"]
        self.episode_velocity_violations += safety_stats["velocity_limit_violations"]
        self.episode_acceleration_violations += safety_stats["acceleration_limit_violations"]
        self.episode_emergency_braking += safety_stats["emergency_braking_events"]

        # 3. Simultaneous state transition & consistent arrival state update
        step_prop_energy = 0.0
        per_uav_prop_energy: Dict[int, float] = {}
        per_uav_smoothness: Dict[int, float] = {}
        newly_arrived: Dict[int, bool] = {}
        curr_dists: Dict[int, float] = {}

        for j in range(self.num_uavs):
            if is_stopped_mask[j]:
                self.velocities[j] = np.zeros(3, dtype=np.float32)
                disp_dist = 0.0
                speed = 0.0
            else:
                dx = float(safe_pos[j][0]) - float(self.positions[j][0])
                dy = float(safe_pos[j][1]) - float(self.positions[j][1])
                dz = float(safe_pos[j][2]) - float(self.positions[j][2])
                disp_dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                self.total_path_length[j] += disp_dist
                self.positions[j] = safe_pos[j]
                inv_dt = 1.0 / max(1e-6, dt)
                vx, vy, vz = dx * inv_dt, dy * inv_dt, dz * inv_dt
                self.velocities[j] = np.array([vx, vy, vz], dtype=np.float32)
                speed = math.sqrt(vx * vx + vy * vy + vz * vz)

            dv_x = float(self.velocities[j][0]) - float(prev_velocities[j][0])
            dv_y = float(self.velocities[j][1]) - float(prev_velocities[j][1])
            dv_z = float(self.velocities[j][2]) - float(prev_velocities[j][2])
            dv_norm = math.sqrt(dv_x * dv_x + dv_y * dv_y + dv_z * dv_z) / max(1e-6, v_max)
            per_uav_smoothness[j] = dv_norm
            if not is_stopped_mask[j]:
                self.cumulative_jerk_sum[j] += dv_norm

            uav_e = self.aero.energy(speed, dt)
            per_uav_prop_energy[j] = uav_e
            step_prop_energy += uav_e
            self.cumulative_prop_energy[j] += uav_e

            gx, gy, gz = float(self.stations[j][0]), float(self.stations[j][1]), float(self.stations[j][2])
            px, py, pz = float(self.positions[j][0]), float(self.positions[j][1]), float(self.positions[j][2])
            curr_d = math.sqrt((px - gx) ** 2 + (py - gy) ** 2 + (pz - gz) ** 2)
            curr_dists[j] = curr_d

            if not is_stopped_mask[j]:
                self.energy_to_goal[j] += uav_e
                self.path_length_to_goal[j] += disp_dist
            else:
                self.service_energy[j] += uav_e

            hold_tol = max(float(p_cfg.reach_tolerance), float(getattr(p_cfg, "deadband_radius", p_cfg.reach_tolerance)))
            entry_tol = float(hold_tol) if self.first_arrival_steps[j] is not None else float(p_cfg.reach_tolerance)
            if curr_d <= entry_tol:
                if self.first_arrival_steps[j] is None:
                    self.first_arrival_steps[j] = self.current_step
                    self.arrival_times[j] = float(self.current_step * dt)
                    newly_arrived[j] = True
                else:
                    newly_arrived[j] = False
                self.arrived_flags[j] = True
                self.station_held[j] = True
            else:
                newly_arrived[j] = False
                if self.first_arrival_steps[j] is not None:
                    self.station_held[j] = False
                # Physical momentum exiting reach_tolerance while braking unsets arrived status
                # unless stop_on_arrival already brought the UAV to full rest inside reach_tolerance.
                if not is_stopped_mask[j]:
                    self.arrived_flags[j] = False

        # Single-pass local obstacle scan reused across reward, observations, and global state
        self._refresh_obs_scans()

        if safety_stats["actual_collisions"] > 0:
            # Synchronize collided_uavs with continuous swept collision detection (never endpoint-only)
            coll_map = safety_stats.get("collided_uav_ids", {})
            for j in range(self.num_uavs):
                if coll_map.get(j, False):
                    self.collided_uavs[j] = True

        # 4. Navigation-only reward ('minimal' first-principles or 'shaped')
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
            if is_stopped_mask[j] and p_cfg.stop_on_arrival:
                individual_rewards[j] = 0.0
                continue

            curr_d = curr_dists[j]
            r_prog = r_cfg.w_progress * (self._prev_d_stations[j] - curr_d)
            r_arr = r_cfg.w_arrival if newly_arrived[j] else 0.0
            r_time = r_cfg.w_time if not self.arrived_flags[j] else 0.0

            r_energy = r_cfg.w_energy * per_uav_prop_energy[j] if is_shaped else 0.0
            r_smooth = r_cfg.w_smoothness * per_uav_smoothness[j] if is_shaped else 0.0

            r_near_obs = 0.0
            r_near_peer = 0.0
            r_bound = 0.0
            if is_shaped:
                min_c_j = self._last_obs_scans[j][0]
                if min_c_j < 8.0:
                    r_near_obs = r_cfg.w_near_obstacle * ((8.0 - max(0.0, min_c_j)) / 8.0)

                px_j, py_j, pz_j = float(self.positions[j][0]), float(self.positions[j][1]), float(self.positions[j][2])
                min_peer_d = 100.0
                for k in range(self.num_uavs):
                    if k != j:
                        d_jk = math.sqrt(
                            (px_j - float(self.positions[k][0])) ** 2
                            + (py_j - float(self.positions[k][1])) ** 2
                            + (pz_j - float(self.positions[k][2])) ** 2
                        )
                        if d_jk < min_peer_d:
                            min_peer_d = d_jk
                peer_thresh = 1.5 * p_cfg.d_safe
                if min_peer_d < peer_thresh:
                    r_near_peer = r_cfg.w_near_peer * ((peer_thresh - max(0.0, min_peer_d)) / peer_thresh)

                d_wall = min(
                    px_j - self.bounds[0],
                    self.bounds[1] - px_j,
                    py_j - self.bounds[2],
                    self.bounds[3] - py_j,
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

        sharing = str(getattr(r_cfg, "reward_sharing", "matched_team")).lower().strip()
        active_ids = [j for j in range(self.num_uavs) if not (is_stopped_mask[j] and p_cfg.stop_on_arrival)]
        if sharing in ("matched_team", "team"):
            # Matched-objective cooperative reward: every active agent optimizes the exact
            # unscaled fleet objective sum_t gamma^t R_t (eliminates 1/len(active_ids) scaling drift).
            for j in range(self.num_uavs):
                individual_rewards[j] = float(reward) if j in active_ids else 0.0
        else:
            # Conserved individual credit assignment: distribute obstacle collisions, peer collisions,
            # safety interventions, and fleet arrival strictly across active UAVs so 100% of team_reward
            # is preserved (sum(individual_rewards) == reward) even when some UAVs have already arrived.
            if active_ids and abs(team_reward) > 0.0:
                per_obs_cols = safety_stats.get("per_uav_obstacle_collisions", {})
                active_obs_sum = sum(float(per_obs_cols.get(j, 0)) for j in active_ids)
                if active_obs_sum > 0.0 and abs(r_obs_col) > 0.0:
                    for j in active_ids:
                        w = float(per_obs_cols.get(j, 0)) / active_obs_sum
                        individual_rewards[j] += r_obs_col * w
                elif abs(r_obs_col) > 0.0:
                    share = r_obs_col / float(len(active_ids))
                    for j in active_ids:
                        individual_rewards[j] += share

                per_peer_cols = safety_stats.get("per_uav_peer_collisions", {})
                active_peer_sum = sum(float(per_peer_cols.get(j, 0)) for j in active_ids)
                if active_peer_sum > 0.0 and abs(r_peer_col) > 0.0:
                    for j in active_ids:
                        w = float(per_peer_cols.get(j, 0)) / active_peer_sum
                        individual_rewards[j] += r_peer_col * w
                elif abs(r_peer_col) > 0.0:
                    share = r_peer_col / float(len(active_ids))
                    for j in active_ids:
                        individual_rewards[j] += share

                per_uav_iv = safety_stats.get("per_uav_interventions", {})
                active_iv_ids = [j for j in active_ids if per_uav_iv.get(j, False)]
                if abs(r_interv) > 0.0:
                    targets = active_iv_ids if active_iv_ids else active_ids
                    iv_share = r_interv / float(len(targets))
                    for j in targets:
                        individual_rewards[j] += iv_share

                if abs(r_fleet) > 0.0:
                    fl_share = r_fleet / float(len(active_ids))
                    for j in active_ids:
                        individual_rewards[j] += fl_share

        self._prev_d_stations = curr_dists

        terminated = False
        if p_cfg.terminate_on_arrival and all_arrived_now:
            terminated = True
        if p_cfg.terminate_on_collision and safety_stats["actual_collisions"] > 0:
            terminated = True

        truncated = self.current_step >= self.episode_length
        done = terminated or truncated

        final_arrived = {j: curr_dists[j] <= p_cfg.reach_tolerance for j in range(self.num_uavs)}
        fleet_arrived = all(final_arrived.values())
        collision_free_fleet_success = fleet_arrived and (self.episode_actual_collisions == 0)
        phys_clean_fleet_success = fleet_arrived and (self.episode_physical_collisions == 0)
        fleet_mission_success = collision_free_fleet_success

        info: Dict[str, Any] = {
            "step_energy": step_prop_energy,
            "propulsion_energy": step_prop_energy,
            "uavs_on_station": sum(1 for v in final_arrived.values() if v),
            "all_arrived": all_arrived_now,
            "fleet_arrived": fleet_arrived,
            "collision_free_fleet_success": collision_free_fleet_success,
            "physical_collision_free_fleet_success": phys_clean_fleet_success,
            "fleet_mission_success": fleet_mission_success,
            "arrival_rate": float(sum(1 for a in self.first_arrival_steps.values() if a is not None) / self.num_uavs * 100.0),
            "final_arrival_rate": float(sum(1 for v in final_arrived.values() if v) / self.num_uavs * 100.0),
            "arrived_flags": dict(self.arrived_flags),
            "was_arrived": dict(is_stopped_mask),
            "final_arrived": final_arrived,
            "fleet_energy_to_goal": float(sum(self.energy_to_goal.values())),
            "fleet_path_length_to_goal": float(sum(self.path_length_to_goal.values())),
            "safety_interventions": interventions,
            "per_uav_interventions": dict(safety_stats.get("per_uav_interventions", {})),
            "proposed_collisions": safety_stats["proposed_collisions"],
            "proposed_obstacle_collisions": safety_stats["proposed_obstacle_collisions"],
            "proposed_peer_collisions": safety_stats["proposed_peer_collisions"],
            "prevented_collisions": safety_stats["prevented_collisions"],
            "prevented_obstacle_collisions": safety_stats["prevented_obstacle_collisions"],
            "prevented_peer_collisions": safety_stats["prevented_peer_collisions"],
            "physical_collisions": safety_stats["physical_collisions"],
            "physical_obstacle_collisions": safety_stats["physical_obstacle_collisions"],
            "physical_peer_collisions": safety_stats["physical_peer_collisions"],
            "safety_margin_violations": safety_stats["safety_margin_violations"],
            "obstacle_margin_violations": safety_stats["obstacle_margin_violations"],
            "peer_margin_violations": safety_stats["peer_margin_violations"],
            "actual_collisions": safety_stats["actual_collisions"],
            "actual_obstacle_collisions": safety_stats["actual_obstacle_collisions"],
            "actual_peer_collisions": safety_stats["actual_peer_collisions"],
            "velocity_limit_violations": safety_stats["velocity_limit_violations"],
            "acceleration_limit_violations": safety_stats["acceleration_limit_violations"],
            "emergency_braking_events": safety_stats["emergency_braking_events"],
            "max_executed_speed": safety_stats["max_executed_speed"],
            "max_executed_accel": safety_stats["max_executed_accel"],
            "kinematic_limits_verified": safety_stats["kinematic_limits_verified"],
            "safety_filter_verified": safety_stats["safety_filter_verified"],
            "min_obstacle_clearance": safety_stats["min_obstacle_clearance"],
            "min_inter_uav_separation": safety_stats["min_inter_uav_separation"],
            "terminated": terminated,
            "truncated": truncated,
            "individual_rewards": individual_rewards,
            "team_reward": team_reward,
            "reward_components": comp_sums,
        }

        if not self.lightweight_telemetry:
            info.update({
                "per_uav_prop_energy": per_uav_prop_energy,
                "per_uav_smoothness": per_uav_smoothness,
                "first_arrival_steps": dict(self.first_arrival_steps),
                "arrival_steps": dict(self.first_arrival_steps),
                "arrival_times": dict(self.arrival_times),
                "station_held": dict(self.station_held),
                "energy_to_goal": dict(self.energy_to_goal),
                "path_length_to_goal": dict(self.path_length_to_goal),
                "service_energy": dict(self.service_energy),
                "fleet_service_energy": float(sum(self.service_energy.values())),
                "goal_distances": curr_dists,
                "fleet_mean_goal_error": float(np.mean(list(curr_dists.values()))),
            })

        return reward, done, info

    def step(self, actions: Dict[int, Any]) -> Tuple[Dict[int, np.ndarray], np.ndarray, float, bool, Dict[str, Any]]:
        """Executes one synchronized multi-UAV navigation step and builds obs/state once."""
        reward, done, info = self._step_physics(actions)
        state = self._get_global_state() if self.build_state else np.zeros(self.state_dim, dtype=np.float32)
        return self._get_observations(), state, reward, done, info

    def validate_scenario_feasibility(self, grid_res: float = 5.0) -> Tuple[bool, str, float]:
        """Validates path existence and physical mission-duration budget for all active UAVs."""
        from models.astar import AStar3DPlanner

        p_cfg = self.cfg.physics
        spawn_margin = (p_cfg.d_safe / 2.0) + p_cfg.obstacle_margin
        for j in range(self.num_uavs):
            if not is_point_valid_3d(self.positions[j], self._obs_table, bounds=self.bounds, margin=spawn_margin):
                return False, f"UAV {j} start position invalid", 0.0
            if not is_point_valid_3d(self.stations[j], self._obs_table, bounds=self.bounds, margin=spawn_margin):
                return False, f"UAV {j} goal position invalid", 0.0
            for k in range(j + 1, self.num_uavs):
                if float(np.linalg.norm(self.positions[j] - self.positions[k])) < p_cfg.d_safe:
                    return False, f"UAV {j}-{k} starts violate d_safe", 0.0
                if float(np.linalg.norm(self.stations[j] - self.stations[k])) < p_cfg.d_safe:
                    return False, f"UAV {j}-{k} goals violate d_safe", 0.0

        planner = AStar3DPlanner(
            obstacles=self.active_obstacles,
            bounds=self.bounds,
            grid_res=float(grid_res),
            d_safe=float(p_cfg.d_safe),
            obstacle_margin=float(p_cfg.obstacle_margin),
        )
        max_req_time_s = 0.0
        avail_time_s = float(self.episode_length * p_cfg.delta_t)
        ramp_s = float(p_cfg.v_max / max(1e-6, p_cfg.a_max))
        for j in range(self.num_uavs):
            path = planner.plan_path(self.positions[j], self.stations[j])
            if path is None or len(path) < 2:
                return False, f"No collision-free 3D path found for UAV {j}", 0.0
            plen = float(sum(np.linalg.norm(b - a) for a, b in zip(path, path[1:])))
            req_t = (plen / max(1e-6, p_cfg.v_max)) + 2.0 * ramp_s
            if req_t > max_req_time_s:
                max_req_time_s = req_t

        if max_req_time_s > 0.90 * avail_time_s:
            return False, f"Insufficient time budget: req={max_req_time_s:.1f}s > 0.9*{avail_time_s:.1f}s", max_req_time_s
        return True, "FEASIBLE", max_req_time_s

    def _get_observations(self) -> Dict[int, np.ndarray]:
        rem_time = max(0.0, float(self.episode_length - self.current_step)) / max(1.0, float(self.episode_length))
        # Physically active UAVs under terminate_on_collision=False must remain visible to peers!
        if self.cfg.physics.terminate_on_collision:
            peer_alive = {j: not self.collided_uavs.get(j, False) for j in range(self.num_uavs)}
        else:
            peer_alive = {j: True for j in range(self.num_uavs)}
        scans = self._last_obs_scans
        return {
            j: build_navigation_uav_obs(
                spec=self.obs_spec,
                uav_id=j,
                positions=self.positions,
                velocities=self.velocities,
                goal_pos=self.stations[j],
                obstacles=self._obs_table,
                arrived=self.arrived_flags.get(j, False),
                remaining_time_frac=rem_time,
                peer_alive=peer_alive,
                precomputed_obs_scan=scans.get(j),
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
            obstacles=self._obs_table,
            arrived_map=self.arrived_flags,
            collided_map=self.collided_uavs,
            remaining_time_frac=rem_time,
            coarse_map_vec=self._coarse_map_vec,
            precomputed_obs_scans=self._last_obs_scans,
        )
