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

from collections import OrderedDict
import math
import time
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
    segment_intersects_any_obstacle_3d,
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
    _VERIFIED_MISSION_CACHE: "OrderedDict[Tuple[Any, ...], Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]]" = OrderedDict()
    _MAX_MISSION_CACHE = 2048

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
        if self.num_uavs < 2 and not (allow_single and self.num_uavs == 1):
            raise ValueError(
                f"MultiUAVEnv requires multi-UAV operation (num_uavs >= 2, got num_uavs={self.num_uavs}). "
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

    def _generate_cooperative_endpoints(
        self,
        sub_mode: str,
        bounds: Tuple[float, float, float, float, float, float],
        spawn_margin: float,
    ) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
        """Generates spatially, temporally, and vertically coupled 3D start/goal missions."""
        x0, x1, y0, y1, z0, z1 = bounds
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        cz = float(self.cfg.airspace.mission_center[2])
        raw_starts: Dict[int, np.ndarray] = {}
        raw_goals: Dict[int, np.ndarray] = {}
        z_lo = max(z0 + 15.0, 20.0)
        z_hi = min(z1 - 15.0, 75.0)
        z_alt = float(np.clip(cz + float(self.rng.uniform(-10.0, 10.0)), z_lo, z_hi))
        style = str(sub_mode).lower().strip()

        def _rot_xy(px: float, py: float, angle: float) -> Tuple[float, float]:
            ca, sa = math.cos(angle), math.sin(angle)
            dx, dy = px - cx, py - cy
            return (
                float(np.clip(cx + ca * dx - sa * dy, x0 + 22.0, x1 - 22.0)),
                float(np.clip(cy + sa * dx + ca * dy, y0 + 22.0, y1 - 22.0)),
            )

        if style == "crossing":
            if self.num_uavs == 4:
                pad_x = 0.22 * (x1 - x0)
                pad_y = 0.22 * (y1 - y0)
                rot = float(self.rng.choice([0.0, 0.5 * math.pi, math.pi, -0.5 * math.pi]) + self.rng.uniform(-0.32, 0.32))
                base_s = [[x0 + pad_x, y0 + pad_y], [x1 - pad_x, y0 + pad_y], [x1 - pad_x, y1 - pad_y], [x0 + pad_x, y1 - pad_y]]
                base_g = [[x1 - pad_x, y1 - pad_y], [x0 + pad_x, y1 - pad_y], [x0 + pad_x, y0 + pad_y], [x1 - pad_x, y0 + pad_y]]
                cr, sr = math.cos(rot), math.sin(rot)
                for j in range(self.num_uavs):
                    r_jit = float(self.rng.uniform(0.94, 1.05))
                    sx = (base_s[j][0] - cx) * r_jit
                    sy = (base_s[j][1] - cy) * r_jit
                    gx = (base_g[j][0] - cx) * r_jit
                    gy = (base_g[j][1] - cy) * r_jit
                    dz_j = float(self.rng.uniform(-2.2, 2.2))
                    raw_starts[j] = np.array([
                        np.clip(cx + cr * sx - sr * sy, x0 + 20.0, x1 - 20.0),
                        np.clip(cy + sr * sx + cr * sy, y0 + 20.0, y1 - 20.0),
                        np.clip(z_alt + dz_j, z_lo, z_hi),
                    ], dtype=np.float32)
                    raw_goals[j] = np.array([
                        np.clip(cx + cr * gx - sr * gy, x0 + 20.0, x1 - 20.0),
                        np.clip(cy + sr * gx + cr * gy, y0 + 20.0, y1 - 20.0),
                        np.clip(z_alt - dz_j, z_lo, z_hi),
                    ], dtype=np.float32)
            else:
                r_cross = min(0.36 * (x1 - x0), 0.36 * (y1 - y0))
                rot = float(self.rng.uniform(-math.pi, math.pi))
                for j in range(self.num_uavs):
                    ang = rot + j * (2.0 * math.pi / float(self.num_uavs))
                    r_jit = r_cross * float(self.rng.uniform(0.94, 1.05))
                    dz_j = float(self.rng.uniform(-2.2, 2.2))
                    raw_starts[j] = np.array([
                        np.clip(cx + r_jit * math.cos(ang), x0 + 20.0, x1 - 20.0),
                        np.clip(cy + r_jit * math.sin(ang), y0 + 20.0, y1 - 20.0),
                        np.clip(z_alt + dz_j, z_lo, z_hi),
                    ], dtype=np.float32)
                    raw_goals[j] = np.array([
                        np.clip(cx - r_jit * math.cos(ang), x0 + 20.0, x1 - 20.0),
                        np.clip(cy - r_jit * math.sin(ang), y0 + 20.0, y1 - 20.0),
                        np.clip(z_alt - dz_j, z_lo, z_hi),
                    ], dtype=np.float32)
            return raw_starts, raw_goals

        if style == "swap":
            r_ring = min(0.34 * (x1 - x0), 0.34 * (y1 - y0))
            rot = float(self.rng.uniform(0.0, 2.0 * math.pi))
            fx = float(np.clip(cx + float(self.rng.uniform(-10.0, 10.0)), x0 + 55.0, x1 - 55.0))
            fy = float(np.clip(cy + float(self.rng.uniform(-10.0, 10.0)), y0 + 55.0, y1 - 55.0))
            for j in range(self.num_uavs):
                ang = rot + j * (2.0 * math.pi / float(self.num_uavs)) + float(self.rng.uniform(-0.10, 0.10))
                rj = r_ring * float(self.rng.uniform(0.93, 1.05))
                dz_j = float(self.rng.uniform(-2.0, 2.0))
                opp_ang = ang + math.pi + float(self.rng.uniform(-0.12, 0.12))
                raw_starts[j] = np.array([
                    np.clip(fx + rj * math.cos(ang), x0 + 20.0, x1 - 20.0),
                    np.clip(fy + rj * math.sin(ang), y0 + 20.0, y1 - 20.0),
                    np.clip(z_alt + dz_j, z_lo, z_hi),
                ], dtype=np.float32)
                raw_goals[j] = np.array([
                    np.clip(fx + rj * math.cos(opp_ang), x0 + 20.0, x1 - 20.0),
                    np.clip(fy + rj * math.sin(opp_ang), y0 + 20.0, y1 - 20.0),
                    np.clip(z_alt - dz_j, z_lo, z_hi),
                ], dtype=np.float32)
            return raw_starts, raw_goals

        if style == "corridor":
            rot = float(self.rng.choice([0.0, 0.5 * math.pi, math.pi, -0.5 * math.pi]) + self.rng.uniform(-0.35, 0.35))
            dy_shift = float(self.rng.uniform(-8.0, 8.0))
            sx = x0 + 28.0
            gx = x1 - 28.0
            if self.num_uavs == 4:
                # Tight shared weaving/overtaking tube: goals keep >= 8m separation (> min_sep) while trajectories weave inside < 5m
                y_start_off = [-7.5, -2.5, 2.5, 7.5]
                y_goal_off = [4.0, 10.5, -10.5, -4.0]
                stags = [-7.0, 5.5, -5.5, 7.0]
                for j in range(4):
                    jit_y = float(self.rng.uniform(-0.8, 0.8))
                    spx, spy = _rot_xy(sx + stags[j], cy + dy_shift + y_start_off[j] + jit_y, rot)
                    gpx, gpy = _rot_xy(gx - stags[j] * 0.7, cy + dy_shift + y_goal_off[j] - jit_y, rot)
                    dz_j = float(self.rng.uniform(-1.5, 1.5))
                    raw_starts[j] = np.array([spx, spy, np.clip(z_alt + dz_j, z_lo, z_hi)], dtype=np.float32)
                    raw_goals[j] = np.array([gpx, gpy, np.clip(z_alt - dz_j, z_lo, z_hi)], dtype=np.float32)
            else:
                cols = max(2, math.ceil(self.num_uavs / 2))
                y_span = np.linspace(-min(24.0, 0.16 * (y1 - y0)), min(24.0, 0.16 * (y1 - y0)), cols)
                for j in range(self.num_uavs):
                    tier = j // cols
                    yi = float(y_span[j % cols])
                    gyi = float(y_span[(cols - 1) - (j % cols)])
                    zi = float(np.clip(z_alt + (tier - 0.5) * 4.5, z_lo, z_hi))
                    spx, spy = _rot_xy(sx, np.clip(cy + dy_shift + yi, y0 + 22.0, y1 - 22.0), rot)
                    gpx, gpy = _rot_xy(gx, np.clip(cy + dy_shift + gyi, y0 + 22.0, y1 - 22.0), rot)
                    raw_starts[j] = np.array([spx, spy, zi], dtype=np.float32)
                    raw_goals[j] = np.array([gpx, gpy, zi], dtype=np.float32)
            return raw_starts, raw_goals

        if style == "opposing":
            rot = float(self.rng.choice([0.0, 0.5 * math.pi, math.pi, -0.5 * math.pi]) + self.rng.uniform(-0.35, 0.35))
            if self.num_uavs == 4:
                lat = float(self.rng.uniform(5.5, 11.5))
                stag_a = float(self.rng.uniform(-4.5, 4.5))
                stag_b = float(self.rng.uniform(-4.5, 4.5))
                z_a = float(self.rng.uniform(-1.6, 1.6))
                z_b = float(self.rng.uniform(-1.6, 1.6))
                raw_pairs = [
                    ([x0 + 28.0 + stag_a, cy - lat, z_a], [x1 - 28.0 - stag_a, cy - lat, -z_a]),
                    ([x1 - 28.0 - stag_a, cy - lat, -z_a], [x0 + 28.0 + stag_a, cy - lat, z_a]),
                    ([x0 + 28.0 + stag_b, cy + lat, z_b], [x1 - 28.0 - stag_b, cy + lat, -z_b]),
                    ([x1 - 28.0 - stag_b, cy + lat, -z_b], [x0 + 28.0 + stag_b, cy + lat, z_b]),
                ]
                for j, (s_xyz, g_xyz) in enumerate(raw_pairs):
                    spx, spy = _rot_xy(s_xyz[0], s_xyz[1], rot)
                    gpx, gpy = _rot_xy(g_xyz[0], g_xyz[1], rot)
                    raw_starts[j] = np.array([spx, spy, np.clip(z_alt + s_xyz[2], z_lo, z_hi)], dtype=np.float32)
                    raw_goals[j] = np.array([gpx, gpy, np.clip(z_alt + g_xyz[2], z_lo, z_hi)], dtype=np.float32)
            else:
                n_lanes = max(1, (self.num_uavs + 1) // 2)
                lane_half = min(40.0, max(14.0, 5.5 * n_lanes))
                lane_ys = np.linspace(-lane_half, lane_half, n_lanes)
                for j in range(self.num_uavs):
                    lane_idx = j // 2
                    side = j % 2
                    yi = cy + float(lane_ys[lane_idx])
                    s_x = (x0 + 26.0) if side == 0 else (x1 - 26.0)
                    g_x = (x1 - 26.0) if side == 0 else (x0 + 26.0)
                    zi = float(np.clip(z_alt + ((lane_idx % 2) - 0.5) * 4.5, z_lo, z_hi))
                    spx, spy = _rot_xy(s_x, yi, rot)
                    gpx, gpy = _rot_xy(g_x, yi, rot)
                    raw_starts[j] = np.array([spx, spy, zi], dtype=np.float32)
                    raw_goals[j] = np.array([gpx, gpy, zi], dtype=np.float32)
            return raw_starts, raw_goals

        if style == "bottleneck":
            rot = float(self.rng.choice([0.0, 0.5 * math.pi, math.pi, -0.5 * math.pi]) + self.rng.uniform(-0.35, 0.35))
            if self.num_uavs == 4:
                spread = float(self.rng.uniform(22.0, 32.0))
                exit_spread = float(self.rng.uniform(4.2, 7.2))
                pts = [
                    ([x0 + 30.0, cy - spread], [x1 - 30.0, cy + exit_spread]),
                    ([x0 + 30.0, cy + spread], [x1 - 30.0, cy - exit_spread]),
                    ([x1 - 30.0, cy - spread], [x0 + 30.0, cy + exit_spread]),
                    ([x1 - 30.0, cy + spread], [x0 + 30.0, cy - exit_spread]),
                ]
                for j, (s_xy, g_xy) in enumerate(pts):
                    spx, spy = _rot_xy(s_xy[0], s_xy[1], rot)
                    gpx, gpy = _rot_xy(g_xy[0], g_xy[1], rot)
                    dz_j = float(self.rng.uniform(-1.2, 1.2))
                    raw_starts[j] = np.array([spx, spy, np.clip(z_alt + dz_j, z_lo, z_hi)], dtype=np.float32)
                    raw_goals[j] = np.array([gpx, gpy, np.clip(z_alt - dz_j, z_lo, z_hi)], dtype=np.float32)
            else:
                n_left = self.num_uavs // 2
                n_right = self.num_uavs - n_left
                s_off_l = np.linspace(-min(46.0, 0.28 * (y1 - y0)), min(46.0, 0.28 * (y1 - y0)), max(1, n_left))
                s_off_r = np.linspace(-min(46.0, 0.28 * (y1 - y0)), min(46.0, 0.28 * (y1 - y0)), max(1, n_right))
                e_off_l = np.linspace(-10.0, 10.0, max(1, n_left))
                e_off_r = np.linspace(-10.0, 10.0, max(1, n_right))
                for j in range(self.num_uavs):
                    is_left = j < n_left
                    k = j if is_left else (j - n_left)
                    n_side = n_left if is_left else n_right
                    sy_off = float(s_off_l[k] if is_left else s_off_r[k])
                    ey_off = -float(e_off_l[k] if is_left else e_off_r[k])
                    dz = ((k % 2) - 0.5) * 4.0 if n_side > 3 else 0.0
                    spx, spy = _rot_xy((x0 + 26.0) if is_left else (x1 - 26.0), np.clip(cy + sy_off, y0 + 22.0, y1 - 22.0), rot)
                    gpx, gpy = _rot_xy((x1 - 26.0) if is_left else (x0 + 26.0), np.clip(cy + ey_off, y0 + 22.0, y1 - 22.0), rot)
                    raw_starts[j] = np.array([spx, spy, np.clip(z_alt + dz, z_lo, z_hi)], dtype=np.float32)
                    raw_goals[j] = np.array([gpx, gpy, np.clip(z_alt - dz, z_lo, z_hi)], dtype=np.float32)
            return raw_starts, raw_goals

        if style == "merging":
            rot = float(self.rng.uniform(-math.pi, math.pi))
            half_w = min(40.0, 0.22 * (y1 - y0))
            y_starts = np.linspace(-half_w, half_w, self.num_uavs)
            # Space downstream endpoints >= 8.0 m (> min_sep=6.5) while crossed lane assignments funnel through central merge throat
            y_goals = np.linspace(-max(12.0, 4.0 * (self.num_uavs - 1)), max(12.0, 4.0 * (self.num_uavs - 1)), self.num_uavs)
            if self.num_uavs == 4:
                perm = np.array([3, 2, 1, 0]) if self.rng.rand() < 0.5 else np.array([2, 3, 0, 1])
            else:
                perm = np.arange(self.num_uavs - 1, -1, -1)
            for j in range(self.num_uavs):
                gi = int(perm[j])
                sx = x0 + 28.0 + float(self.rng.uniform(-1.5, 1.5))
                gx = x1 - 30.0
                spx, spy = _rot_xy(sx, cy + float(y_starts[j]), rot)
                gpx, gpy = _rot_xy(gx, cy + float(y_goals[gi]), rot)
                dz_j = float(self.rng.uniform(-1.2, 1.2))
                raw_starts[j] = np.array([spx, spy, np.clip(z_alt + dz_j, z_lo, z_hi)], dtype=np.float32)
                raw_goals[j] = np.array([gpx, gpy, np.clip(z_alt - dz_j, z_lo, z_hi)], dtype=np.float32)
            return raw_starts, raw_goals

        # "obstacle_constrained": opposite perimeter sectors crossing through interior obstacles & narrow gaps
        rot = float(self.rng.uniform(0.0, 2.0 * math.pi))
        r_outer = min(0.36 * (x1 - x0), 0.36 * (y1 - y0))
        arc_span = max(1, self.num_uavs)
        for j in range(self.num_uavs):
            ang = rot + j * (2.0 * math.pi / float(arc_span)) + float(self.rng.uniform(-0.15, 0.15))
            lat_off = float(self.rng.uniform(-8.0, 8.0))
            dz_j = float(self.rng.uniform(-2.0, 2.0))
            r_s = r_outer * float(self.rng.uniform(0.90, 1.04))
            r_g = r_outer * float(self.rng.uniform(0.90, 1.04))
            raw_starts[j] = np.array([
                np.clip(cx + r_s * math.cos(ang) - lat_off * math.sin(ang), x0 + 22.0, x1 - 22.0),
                np.clip(cy + r_s * math.sin(ang) + lat_off * math.cos(ang), y0 + 22.0, y1 - 22.0),
                np.clip(z_alt + dz_j, z_lo, z_hi),
            ], dtype=np.float32)
            raw_goals[j] = np.array([
                np.clip(cx - r_g * math.cos(ang) + lat_off * math.sin(ang), x0 + 22.0, x1 - 22.0),
                np.clip(cy - r_g * math.sin(ang) - lat_off * math.cos(ang), y0 + 22.0, y1 - 22.0),
                np.clip(z_alt - dz_j, z_lo, z_hi),
            ], dtype=np.float32)
        return raw_starts, raw_goals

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

        coop_styles = ("obstacle_constrained", "crossing", "opposing", "swap", "bottleneck", "merging")
        coop_weights = (0.28, 0.20, 0.16, 0.14, 0.12, 0.10)

        def _sample_mode_endpoints(attempt_idx: int) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], bool]:
            rs: Dict[int, np.ndarray] = {}
            rg: Dict[int, np.ndarray] = {}
            intended_coop = False
            if start_positions is not None and goal_positions is not None:
                for j in range(self.num_uavs):
                    rs[j] = np.asarray(start_positions[j], dtype=np.float32)
                    rg[j] = np.asarray(goal_positions[j], dtype=np.float32)
                return rs, rg, False

            if scenario_mode == "single_obstacle":
                z_alt = float(np.clip(cz, z0 + 15.0, z1 - 15.0))
                if self.num_uavs == 1:
                    rs[0] = np.array([50.0, 100.0, z_alt], dtype=np.float32)
                    rg[0] = np.array([150.0, 100.0, z_alt], dtype=np.float32)
                else:
                    pairs = [
                        ([45.0, 88.0, z_alt], [155.0, 112.0, z_alt]),
                        ([45.0, 112.0, z_alt], [155.0, 88.0, z_alt]),
                        ([155.0, 88.0, z_alt], [45.0, 112.0, z_alt]),
                        ([155.0, 112.0, z_alt], [45.0, 88.0, z_alt]),
                    ]
                    for j in range(min(4, self.num_uavs)):
                        rs[j] = np.array(pairs[j][0], dtype=np.float32)
                        rg[j] = np.array(pairs[j][1], dtype=np.float32)
                    if self.num_uavs > 4:
                        rs, rg = self._generate_cooperative_endpoints("obstacle_constrained", self.bounds, spawn_margin)
                return rs, rg, False

            if scenario_mode == "obstacle_free":
                if self.num_uavs >= 2 and (attempt_idx > 0 or self.rng.rand() < 0.35):
                    sub = str(self.rng.choice(["crossing", "merging"]))
                    rs, rg = self._generate_cooperative_endpoints(sub, self.bounds, spawn_margin)
                    return rs, rg, True
                for j in range(self.num_uavs):
                    rs[j] = np.array([
                        float(self.rng.uniform(x0 + 25.0, x1 - 25.0)),
                        float(self.rng.uniform(y0 + 25.0, y1 - 25.0)),
                        float(self.rng.uniform(max(z0 + 15.0, 20.0), min(z1 - 15.0, 70.0))),
                    ], dtype=np.float32)
                    rg[j] = np.array([
                        float(self.rng.uniform(x0 + 25.0, x1 - 25.0)),
                        float(self.rng.uniform(y0 + 25.0, y1 - 25.0)),
                        float(self.rng.uniform(max(z0 + 15.0, 20.0), min(z1 - 15.0, 70.0))),
                    ], dtype=np.float32)
                return rs, rg, False

            if scenario_mode in ("crossing", "opposing", "corridor", "bottleneck", "swap", "merging", "obstacle_constrained") and self.num_uavs >= 2:
                rs, rg = self._generate_cooperative_endpoints(scenario_mode, self.bounds, spawn_margin)
                return rs, rg, True

            mixed_modes = (
                "nav_general", "cluttered", "unseen", "heldout", "heldout_archipelago", "heldout_gauntlet",
                "random_clutter", "sparse", "eight_obstacles", "moderate", "dense", "chokepoint", "canyon",
                "spheres", "randomized",
            )
            if scenario_mode in mixed_modes:
                if self.num_uavs >= 2 and (attempt_idx > 0 or self.rng.rand() >= 0.12):
                    if attempt_idx >= 2:
                        sub = str(self.rng.choice(["crossing", "swap", "obstacle_constrained"]))
                    elif scenario_mode == "canyon":
                        sub = str(self.rng.choice(["opposing", "bottleneck", "corridor", "obstacle_constrained"]))
                    elif scenario_mode == "chokepoint":
                        sub = str(self.rng.choice(["bottleneck", "obstacle_constrained", "crossing", "opposing"]))
                    else:
                        sub = str(self.rng.choice(coop_styles, p=coop_weights))
                    rs, rg = self._generate_cooperative_endpoints(sub, self.bounds, spawn_margin)
                    return rs, rg, True
                for j in range(self.num_uavs):
                    rs[j] = np.array([
                        float(self.rng.uniform(x0 + 25.0, x1 - 25.0)),
                        float(self.rng.uniform(y0 + 25.0, y1 - 25.0)),
                        float(self.rng.uniform(max(z0 + 15.0, 20.0), min(z1 - 15.0, 70.0))),
                    ], dtype=np.float32)
                    rg[j] = np.array([
                        float(self.rng.uniform(x0 + 25.0, x1 - 25.0)),
                        float(self.rng.uniform(y0 + 25.0, y1 - 25.0)),
                        float(self.rng.uniform(max(z0 + 15.0, 20.0), min(z1 - 15.0, 70.0))),
                    ], dtype=np.float32)
                return rs, rg, False

            for j in range(self.num_uavs):
                angle = j * (2.0 * np.pi / max(1, self.num_uavs))
                rs[j] = np.array([
                    cx + nominal_start_radius * np.cos(angle),
                    cy + nominal_start_radius * np.sin(angle),
                    cz,
                ], dtype=np.float32)
                rg[j] = np.array([
                    cx + station_radius * np.cos(angle),
                    cy + station_radius * np.sin(angle),
                    cz,
                ], dtype=np.float32)
            return rs, rg, False

        def _populate_and_repair(rs: Dict[int, np.ndarray], rg: Dict[int, np.ndarray]) -> None:
            if start_positions is not None and goal_positions is not None:
                for j in range(self.num_uavs):
                    self.positions[j] = np.asarray(rs[j], dtype=np.float32).copy()
                    self.stations[j] = np.asarray(rg[j], dtype=np.float32).copy()
                    self.velocities[j] = np.zeros(3, dtype=np.float32)
                return

            c_ratio = float(np.clip(curriculum_ratio, 0.05, 1.0))
            if c_ratio < 0.999:
                eff_scale = 0.30 + 0.70 * c_ratio
                for j in range(self.num_uavs):
                    delta_sg = rg[j] - rs[j]
                    chord = float(np.linalg.norm(delta_sg))
                    if chord > 30.0:
                        target_chord = max(30.0, chord * eff_scale)
                        if str(scenario_mode).lower().strip() == "default":
                            rg[j] = (rs[j] + (delta_sg / chord) * target_chord).astype(np.float32)
                        else:
                            # Symmetric contraction around midpoint preserves spatiotemporal crossings!
                            mid = 0.5 * (rs[j] + rg[j])
                            u_dir = delta_sg / chord
                            half = 0.5 * target_chord
                            rs[j] = np.array([
                                np.clip(mid[0] - u_dir[0] * half, x0 + 8.0, x1 - 8.0),
                                np.clip(mid[1] - u_dir[1] * half, y0 + 8.0, y1 - 8.0),
                                np.clip(mid[2] - u_dir[2] * half, z0 + 8.0, z1 - 8.0),
                            ], dtype=np.float32)
                            rg[j] = np.array([
                                np.clip(mid[0] + u_dir[0] * half, x0 + 8.0, x1 - 8.0),
                                np.clip(mid[1] + u_dir[1] * half, y0 + 8.0, y1 - 8.0),
                                np.clip(mid[2] + u_dir[2] * half, z0 + 8.0, z1 - 8.0),
                            ], dtype=np.float32)

            accepted_starts: List[np.ndarray] = []
            accepted_goals: List[np.ndarray] = []
            for j in range(self.num_uavs):
                sp = self._repair_or_sample_point(rs[j], accepted_starts, spawn_margin, min_sep, self.rng)
                self.positions[j] = sp
                accepted_starts.append(sp)

                gp = self._repair_or_sample_point(rg[j], accepted_goals, spawn_margin, min_sep, self.rng)
                if float(np.linalg.norm(gp - sp)) < 30.0:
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

        raw_starts, raw_goals, is_intended_coop = _sample_mode_endpoints(0)
        _populate_and_repair(raw_starts, raw_goals)

        if start_positions is None and goal_positions is None and self.num_uavs >= 2 and is_intended_coop:
            p_cfg = self.cfg.physics
            pl_cfg = self.cfg.planner
            m_key = (
                str(scenario_mode).lower().strip(),
                int(self.last_seed),
                round(float(curriculum_ratio), 4),
                int(self.num_uavs),
                int(self.episode_length),
                tuple(round(float(b), 3) for b in self.bounds),
                tuple(round(float(c), 3) for c in self.cfg.airspace.mission_center),
                round(float(p_cfg.start_radius), 3),
                round(float(p_cfg.station_radius), 3),
                round(float(p_cfg.d_safe), 3),
                round(float(p_cfg.obstacle_margin), 3),
                round(float(p_cfg.v_max), 3),
                round(float(p_cfg.a_max), 3),
                round(float(p_cfg.delta_t), 4),
                round(float(p_cfg.reach_tolerance), 3),
                bool(p_cfg.stop_on_arrival),
                bool(p_cfg.enable_safety_filter),
                round(float(pl_cfg.voxel_resolution), 3),
                round(float(pl_cfg.region_size), 3),
                round(float(pl_cfg.lookahead_dist), 3),
                round(float(pl_cfg.decel_dist), 3),
                self._obs_table.obstacles,
            )
            cached_mission = self._VERIFIED_MISSION_CACHE.get(m_key)
            if cached_mission is not None:
                self._VERIFIED_MISSION_CACHE.move_to_end(m_key)
                c_pos, c_sta = cached_mission
                for j in range(self.num_uavs):
                    self.positions[j] = np.copy(c_pos[j])
                    self.stations[j] = np.copy(c_sta[j])
            else:
                dt_nom = float(p_cfg.delta_t)
                vmax_nom = float(p_cfg.v_max)
                amax_nom = float(p_cfg.a_max)
                max_single_reach = sum(
                    min(vmax_nom, (k + 1) * amax_nom * dt_nom) * dt_nom
                    for k in range(max(1, int(self.episode_length)))
                )
                require_horizon_conflict = max_single_reach >= 0.45 * min(x1 - x0, y1 - y0)

                def _accepted(d_res: Dict[str, Any]) -> bool:
                    valid_paths = bool(d_res.get("nominal_paths_valid", False))
                    if not valid_paths:
                        return False
                    if require_horizon_conflict:
                        return int(d_res.get("predicted_conflicting_pairs", 0)) >= 1
                    return True

                best_diff = self.assess_nominal_interaction_difficulty(
                    grid_res=float(self.cfg.planner.voxel_resolution),
                    max_expansions=8000,
                    use_hpa=True,
                )
                if not _accepted(best_diff):
                    best_valid_pos = {j: np.copy(self.positions[j]) for j in range(self.num_uavs)} if best_diff.get("nominal_paths_valid") else None
                    best_valid_sta = {j: np.copy(self.stations[j]) for j in range(self.num_uavs)} if best_diff.get("nominal_paths_valid") else None
                    best_score = (
                        1 if best_diff.get("nominal_paths_valid", False) else 0,
                        int(best_diff.get("predicted_conflicting_pairs", 0)),
                        -float(best_diff["predicted_min_inter_uav_dist_m"]) if best_diff.get("predicted_min_inter_uav_dist_m") is not None else -float("inf"),
                    )
                    for attempt_k in range(1, 12):
                        rs_try, rg_try, _ = _sample_mode_endpoints(attempt_k)
                        _populate_and_repair(rs_try, rg_try)
                        diff_try = self.assess_nominal_interaction_difficulty(
                            grid_res=float(self.cfg.planner.voxel_resolution),
                            max_expansions=8000,
                            use_hpa=True,
                        )
                        try_score = (
                            1 if diff_try.get("nominal_paths_valid", False) else 0,
                            int(diff_try.get("predicted_conflicting_pairs", 0)),
                            -float(diff_try["predicted_min_inter_uav_dist_m"]) if diff_try.get("predicted_min_inter_uav_dist_m") is not None else -float("inf"),
                        )
                        if try_score > best_score:
                            best_score = try_score
                            best_diff = diff_try
                            best_valid_pos = {j: np.copy(self.positions[j]) for j in range(self.num_uavs)}
                            best_valid_sta = {j: np.copy(self.stations[j]) for j in range(self.num_uavs)}
                        if _accepted(best_diff):
                            break

                    if not _accepted(best_diff):
                        raise RuntimeError(
                            f"Failed to generate verified cooperative mission for scenario_mode='{scenario_mode}', "
                            f"seed={self.last_seed}, curriculum_ratio={curriculum_ratio}: "
                            f"nominal_paths_valid={best_diff.get('nominal_paths_valid')}, "
                            f"predicted_conflicting_pairs={best_diff.get('predicted_conflicting_pairs')}, "
                            f"min_dist={best_diff.get('predicted_min_inter_uav_dist_m')}."
                        )
                    if best_valid_pos is not None and best_valid_sta is not None:
                        for j in range(self.num_uavs):
                            self.positions[j] = best_valid_pos[j]
                            self.stations[j] = best_valid_sta[j]

                self._VERIFIED_MISSION_CACHE[m_key] = (
                    {j: np.copy(self.positions[j]) for j in range(self.num_uavs)},
                    {j: np.copy(self.stations[j]) for j in range(self.num_uavs)},
                )
                if len(self._VERIFIED_MISSION_CACHE) > self._MAX_MISSION_CACHE:
                    self._VERIFIED_MISSION_CACHE.popitem(last=False)

        # Post-spawn invariant assertion: preserve explicit caller overrides verbatim while enforcing
        # declared obstacle_margin, airspace bounds, and pairwise d_safe when safety filtering is active.
        if start_positions is not None and goal_positions is not None:
            check_margin = float(self.cfg.physics.obstacle_margin) if self.cfg.physics.enable_safety_filter else 0.0
        else:
            check_margin = spawn_margin
        for j in range(self.num_uavs):
            assert is_point_valid_3d(self.positions[j], self._obs_table, bounds=self.bounds, margin=check_margin), (
                f"Invalid UAV {j} spawn {self.positions[j]} inside obstacle/margin (margin={check_margin})."
            )
            assert is_point_valid_3d(self.stations[j], self._obs_table, bounds=self.bounds, margin=check_margin), (
                f"Invalid UAV {j} goal {self.stations[j]} inside obstacle/margin (margin={check_margin})."
            )
        if self.cfg.physics.enable_safety_filter and start_positions is not None and goal_positions is not None:
            req_sep = max(0.0, float(self.cfg.physics.d_safe) - 1e-3)
            for ja in range(self.num_uavs):
                for jb in range(ja + 1, self.num_uavs):
                    d_start = float(np.linalg.norm(self.positions[ja] - self.positions[jb]))
                    assert d_start >= req_sep, (
                        f"Invalid explicit start_positions: UAV {ja} and UAV {jb} separation "
                        f"{d_start:.3f}m < d_safe={self.cfg.physics.d_safe:.3f}m with safety filter enabled."
                    )
                    d_goal = float(np.linalg.norm(self.stations[ja] - self.stations[jb]))
                    assert d_goal >= req_sep, (
                        f"Invalid explicit goal_positions: UAV {ja} and UAV {jb} separation "
                        f"{d_goal:.3f}m < d_safe={self.cfg.physics.d_safe:.3f}m with safety filter enabled."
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
        self.last_safety_filter_ms: float = 0.0
        self.cumulative_safety_filter_ms: float = 0.0
        self.last_obs_scan_ms: float = 0.0
        self.last_obs_build_ms: float = 0.0
        self.last_step_physics_ms: float = 0.0
        self.fleet_completion_time_s: Optional[float] = None
        self._fleet_bonus_awarded = False
        self._last_conflict_flags = {j: False for j in range(self.num_uavs)}
        self._refresh_obs_scans()

    def _refresh_obs_scans(self) -> None:
        t0 = time.perf_counter()
        sens_r = float(self.cfg.perception.sensing_radius)
        self._last_obs_scans = {
            j: nearest_and_sensed_obstacles_3d(self.positions[j], self._obs_table, sensing_radius=sens_r, margin=0.0)
            for j in range(self.num_uavs)
        }
        self.last_obs_scan_ms = (time.perf_counter() - t0) * 1000.0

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
        t_sf0 = time.perf_counter()
        safe_pos, interventions = self.safety.filter_trajectories(
            proposed_pos,
            self.positions,
            enable_filter=enable_filter,
            prev_velocities=prev_velocities,
            v_max=v_max,
            a_max=a_max,
            delta_t=dt,
        )
        sf_ms = (time.perf_counter() - t_sf0) * 1000.0
        self.last_safety_filter_ms = sf_ms
        self.cumulative_safety_filter_ms += sf_ms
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
                if not self.arrived_flags[j]:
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
                # and clears active station-capture timestamp until UAV re-stabilizes inside goal.
                if not is_stopped_mask[j]:
                    self.arrived_flags[j] = False
                    self.arrival_times[j] = None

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

        v_max_ref = max(1e-4, float(p_cfg.v_max))
        sens_r = float(self.cfg.perception.sensing_radius)
        close_peer_margin = min(sens_r, max(1.7 * float(p_cfg.d_safe), 8.5))
        cpa_range = min(sens_r, 22.0)
        cpa_safe_horizon = 1.8 * float(p_cfg.d_safe)

        for j in range(self.num_uavs):
            self._last_conflict_flags[j] = False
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
                    if min_c_j < 7.0:
                        self._last_conflict_flags[j] = True

                px_j, py_j, pz_j = float(self.positions[j][0]), float(self.positions[j][1]), float(self.positions[j][2])
                vx_j, vy_j, vz_j = float(self.velocities[j][0]), float(self.velocities[j][1]), float(self.velocities[j][2])
                for k in range(self.num_uavs):
                    if k == j:
                        continue
                    dp_x = float(self.positions[k][0]) - px_j
                    dp_y = float(self.positions[k][1]) - py_j
                    dp_z = float(self.positions[k][2]) - pz_j
                    d_jk = math.sqrt(dp_x * dp_x + dp_y * dp_y + dp_z * dp_z)
                    if d_jk > 1e-4 and d_jk < cpa_range:
                        if d_jk < close_peer_margin:
                            r_near_peer += r_cfg.w_near_peer * ((close_peer_margin - d_jk) / close_peer_margin)
                            self._last_conflict_flags[j] = True
                        dv_x = vx_j - float(self.velocities[k][0])
                        dv_y = vy_j - float(self.velocities[k][1])
                        dv_z = vz_j - float(self.velocities[k][2])
                        dot_dp_dv = dp_x * dv_x + dp_y * dv_y + dp_z * dv_z
                        v_close = dot_dp_dv / d_jk
                        if v_close > 0.25:
                            dv_sq = dv_x * dv_x + dv_y * dv_y + dv_z * dv_z
                            t_cpa = dot_dp_dv / max(1e-4, dv_sq)
                            if t_cpa < 0.0:
                                t_cpa = 0.0
                            elif t_cpa > 2.5:
                                t_cpa = 2.5
                            cpa_x = dp_x - t_cpa * dv_x
                            cpa_y = dp_y - t_cpa * dv_y
                            cpa_z = dp_z - t_cpa * dv_z
                            d_cpa = math.sqrt(cpa_x * cpa_x + cpa_y * cpa_y + cpa_z * cpa_z)
                            if d_cpa < cpa_safe_horizon:
                                self._last_conflict_flags[j] = True
                                c_ratio_v = min(1.0, v_close / v_max_ref)
                                r_near_peer += float(getattr(r_cfg, "w_peer_cpa", -1.20)) * ((cpa_safe_horizon - d_cpa) / cpa_safe_horizon) * c_ratio_v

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
        if fleet_arrived and self.fleet_completion_time_s is None:
            arr_t_vals = [self.arrival_times[j] for j in range(self.num_uavs) if self.arrival_times[j] is not None]
            self.fleet_completion_time_s = float(max(arr_t_vals)) if len(arr_t_vals) == self.num_uavs else float(self.current_step * dt)
        elif not fleet_arrived:
            self.fleet_completion_time_s = None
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
            "safety_filter_time_ms": sf_ms,
            "fleet_completion_time_s": self.fleet_completion_time_s,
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
        t_phys0 = time.perf_counter()
        reward, done, info = self._step_physics(actions)
        self.last_step_physics_ms = (time.perf_counter() - t_phys0) * 1000.0
        obs = self._get_observations()
        state = self._get_global_state() if self.build_state else np.zeros(self.state_dim, dtype=np.float32)
        info["obs_build_time_ms"] = float(self.last_obs_scan_ms + self.last_obs_build_ms)
        info["step_physics_time_ms"] = float(self.last_step_physics_ms)
        return obs, state, reward, done, info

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
            use_grid_cache=False,
        )
        max_req_time_s = 0.0
        avail_time_s = float(self.episode_length * p_cfg.delta_t)
        ramp_s = float(p_cfg.v_max / max(1e-6, p_cfg.a_max))
        nom_paths: Dict[int, List[np.ndarray]] = {}
        for j in range(self.num_uavs):
            path = planner.plan_path(self.positions[j], self.stations[j])
            if path is None or len(path) < 2:
                return False, f"No collision-free 3D path found for UAV {j}", 0.0
            nom_paths[j] = path
            plen = float(sum(np.linalg.norm(b - a) for a, b in zip(path, path[1:])))
            req_t = (plen / max(1e-6, p_cfg.v_max)) + 2.0 * ramp_s
            if req_t > max_req_time_s:
                max_req_time_s = req_t
        self._last_nominal_paths = nom_paths

        if max_req_time_s > 0.90 * avail_time_s:
            return False, f"Insufficient time budget: req={max_req_time_s:.1f}s > 0.9*{avail_time_s:.1f}s", max_req_time_s
        return True, "FEASIBLE", max_req_time_s

    @staticmethod
    def _closest_segment_pair_dist(
        p0: np.ndarray, p1: np.ndarray, q0: np.ndarray, q1: np.ndarray
    ) -> float:
        """Exact continuous minimum Euclidean distance over t in [0, 1] for constant-velocity segments."""
        dp = p1 - p0
        dq = q1 - q0
        dr = p0 - q0
        dv = dp - dq
        dv2 = float(dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2])
        if dv2 < 1e-12:
            t_star = 0.0
        else:
            t_star = float(min(max(-(dr[0] * dv[0] + dr[1] * dv[1] + dr[2] * dv[2]) / dv2, 0.0), 1.0))
        dx = float(dr[0] + t_star * dv[0])
        dy = float(dr[1] + t_star * dv[1])
        dz = float(dr[2] + t_star * dv[2])
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    def simulate_nominal_kinematic_trajectories(
        self,
        paths: Optional[Dict[int, List[np.ndarray]]] = None,
        grid_res: float = 10.0,
        max_expansions: int = 8000,
        use_hpa: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Simulates each UAV independently along its nominal route under real acceleration/PurePursuit kinematics.

        Accounts for acceleration ramps (`a_max`), speed limits (`v_max`), `PurePursuit3DController`
        lookahead + terminal deceleration, `reach_tolerance` arrival holding, and obstacle-only projection
        (with ZERO inter-UAV peer avoidance) to produce true time-parameterized uncoordinated trajectories.
        Failed reference planning is reported honestly (`nominal_paths_valid=False`) rather than replaced
        with a straight-line fallback through obstacles.
        """
        from models.astar import AStar3DPlanner, PurePursuit3DController
        from models.hpa import HierarchicalAStar

        p_cfg = self.cfg.physics
        pl_cfg = self.cfg.planner
        nom_paths: Dict[int, List[np.ndarray]] = {}
        planning_valid: Dict[int, bool] = {}
        if paths is not None and len(paths) >= self.num_uavs:
            for j in range(self.num_uavs):
                p = paths[j]
                ok = bool(p is not None and len(p) >= 2)
                planning_valid[j] = ok
                nom_paths[j] = [np.asarray(pt, dtype=np.float32) for pt in p] if ok else []
        else:
            x0, x1, y0, y1, _, _ = self.bounds
            hpa_ok = (min(x1 - x0, y1 - y0) >= 60.0) and (float(pl_cfg.region_size) >= 10.0)
            if use_hpa is not None:
                hpa_ok = bool(use_hpa) and hpa_ok
            if hpa_ok:
                planner = HierarchicalAStar(
                    obstacles=self.active_obstacles,
                    bounds=self.bounds,
                    grid_res=float(pl_cfg.voxel_resolution),
                    region_size=float(pl_cfg.region_size),
                    d_safe=float(p_cfg.d_safe),
                    obstacle_margin=float(p_cfg.obstacle_margin),
                    max_abstract_expansions=int(max_expansions),
                    max_fine_expansions=int(max_expansions),
                    enable_disk_cache=False,
                    use_static_cache=False,
                )
            else:
                planner = AStar3DPlanner(
                    obstacles=self.active_obstacles,
                    bounds=self.bounds,
                    grid_res=float(grid_res),
                    d_safe=float(p_cfg.d_safe),
                    obstacle_margin=float(p_cfg.obstacle_margin),
                    use_grid_cache=False,
                )
            for j in range(self.num_uavs):
                p, _, _ = planner.plan_path_with_details(
                    self.positions[j], self.stations[j], max_expansions=int(max_expansions)
                )
                ok = bool(p is not None and len(p) >= 2)
                planning_valid[j] = ok
                nom_paths[j] = p if ok else []

        failed_uavs = [j for j in range(self.num_uavs) if not planning_valid.get(j, False)]
        if failed_uavs:
            return {
                "nominal_paths_valid": False,
                "failed_uavs": failed_uavs,
                "nom_paths": nom_paths,
                "trajs": {j: np.asarray([self.positions[j]], dtype=np.float32) for j in range(self.num_uavs)},
                "speeds": {j: np.zeros(1, dtype=np.float32) for j in range(self.num_uavs)},
                "arrival_steps": {j: None for j in range(self.num_uavs)},
            }

        dt = float(p_cfg.delta_t)
        v_max = float(p_cfg.v_max)
        a_max = float(p_cfg.a_max)
        max_dv = float(a_max * dt)
        reach_tol = float(p_cfg.reach_tolerance)
        sf_obs = (
            SafetyFilter(
                obstacles=self._obs_table,
                d_safe=0.0,
                obstacle_margin=float(p_cfg.obstacle_margin),
                bounds=self.bounds,
            )
            if self._obs_table.count > 0
            else None
        )

        horizon_steps = max(1, int(self.episode_length))
        trajs: Dict[int, np.ndarray] = {}
        speeds: Dict[int, np.ndarray] = {}
        arrival_steps: Dict[int, Optional[int]] = {}
        for j in range(self.num_uavs):
            ctrl = PurePursuit3DController(
                waypoints=nom_paths[j],
                v_max=v_max,
                lookahead_dist=float(pl_cfg.lookahead_dist),
                acceptance_radius=reach_tol,
                decel_dist=float(pl_cfg.decel_dist),
                a_max=a_max,
            )
            pos = np.copy(self.positions[j]).astype(np.float32)
            vel = np.zeros(3, dtype=np.float32)
            goal = self.stations[j]
            pts = [np.copy(pos)]
            spds = [0.0]
            arrived = False
            arr_k: Optional[int] = None

            for step_k in range(1, horizon_steps + 1):
                pv_speed = float(np.linalg.norm(vel))
                if arrived and p_cfg.stop_on_arrival:
                    if pv_speed <= max_dv + 1e-4:
                        vel = np.zeros(3, dtype=np.float32)
                        pts.append(np.copy(pos))
                        spds.append(0.0)
                        break
                    scale = (pv_speed - max_dv) / pv_speed
                    v_cmd = vel * scale
                else:
                    _, cmd_vel, _, _ = ctrl.step(pos, dt=dt)
                    dv = cmd_vel - vel
                    dv_norm = float(np.linalg.norm(dv))
                    if dv_norm > max_dv and dv_norm > 1e-8:
                        v_cmd = vel + dv * (max_dv / dv_norm)
                    else:
                        v_cmd = cmd_vel
                    v_norm = float(np.linalg.norm(v_cmd))
                    if v_norm > v_max and v_norm > 1e-8:
                        v_cmd = v_cmd * (v_max / v_norm)

                next_pos = (pos + v_cmd * dt).astype(np.float32)
                if sf_obs is not None and segment_intersects_any_obstacle_3d(
                    pos, next_pos, self._obs_table, margin=float(p_cfg.obstacle_margin)
                ):
                    safe_map, _ = sf_obs.filter_trajectories(
                        {0: next_pos},
                        {0: pos},
                        enable_filter=True,
                        prev_velocities={0: vel},
                        v_max=v_max,
                        a_max=a_max,
                        delta_t=dt,
                    )
                    next_pos = safe_map[0]
                else:
                    xb0, xb1, yb0, yb1, zb0, zb1 = self.bounds
                    next_pos = np.array([
                        min(max(float(next_pos[0]), xb0), xb1),
                        min(max(float(next_pos[1]), yb0), yb1),
                        min(max(float(next_pos[2]), zb0), zb1),
                    ], dtype=np.float32)
                vel = ((next_pos - pos) / max(1e-6, dt)).astype(np.float32)
                pos = next_pos
                pts.append(np.copy(pos))
                spds.append(float(np.linalg.norm(vel)))
                if (not arrived) and float(np.linalg.norm(pos - goal)) <= reach_tol:
                    arrived = True
                    arr_k = step_k
            trajs[j] = np.asarray(pts, dtype=np.float32)
            speeds[j] = np.asarray(spds, dtype=np.float32)
            arrival_steps[j] = arr_k

        return {
            "nominal_paths_valid": True,
            "failed_uavs": [],
            "nom_paths": nom_paths,
            "trajs": trajs,
            "speeds": speeds,
            "arrival_steps": arrival_steps,
        }

    def assess_nominal_interaction_difficulty(
        self,
        paths: Optional[Dict[int, List[np.ndarray]]] = None,
        grid_res: float = 10.0,
        max_expansions: int = 8000,
        use_hpa: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Measures mission spatiotemporal interaction difficulty under physics-accurate uncoordinated rollouts.

        Uses `PurePursuit3DController`, longitudinal acceleration (`a_max`), terminal deceleration,
        and continuous intra-step 3D pairwise distances (with ZERO peer avoidance) so geometric-only
        crossings separated in time are distinguished from genuine simultaneous `d_safe` conflicts.
        """
        p_cfg = self.cfg.physics
        d_safe = float(p_cfg.d_safe)
        sens_r = float(self.cfg.perception.sensing_radius)
        dt = float(p_cfg.delta_t)
        x0, x1, y0, y1, z0, z1 = self.bounds
        cell_size = max(25.0, float(self.cfg.planner.region_size))

        if self.num_uavs < 2:
            return {
                "interaction_difficulty": "low",
                "nominal_paths_valid": True,
                "failed_uavs": [],
                "predicted_conflicting_pairs": 0,
                "predicted_min_inter_uav_dist_m": None,
                "predicted_safety_violations": 0,
                "predicted_time_to_cpa_s": 0.0,
                "predicted_shared_regions": 0,
                "predicted_peer_sensing_pct": 0.0,
                "predicted_simultaneous_conflict_uavs": 0,
                "predicted_spatial_min_dist_m": None,
                "predicted_crossing_time_gap_s": 0.0,
                "predicted_near_miss_pairs": 0,
            }

        sim = self.simulate_nominal_kinematic_trajectories(
            paths=paths, grid_res=grid_res, max_expansions=max_expansions, use_hpa=use_hpa
        )
        if not sim.get("nominal_paths_valid", False):
            return {
                "interaction_difficulty": "invalid",
                "nominal_paths_valid": False,
                "failed_uavs": list(sim.get("failed_uavs", [])),
                "predicted_conflicting_pairs": 0,
                "predicted_min_inter_uav_dist_m": None,
                "predicted_safety_violations": 0,
                "predicted_time_to_cpa_s": None,
                "predicted_shared_regions": 0,
                "predicted_peer_sensing_pct": 0.0,
                "predicted_simultaneous_conflict_uavs": 0,
                "predicted_spatial_min_dist_m": None,
                "predicted_crossing_time_gap_s": None,
                "predicted_near_miss_pairs": 0,
            }
        trajs = sim["trajs"]
        max_T = max(len(t) for t in trajs.values())
        padded: Dict[int, np.ndarray] = {}
        for j in range(self.num_uavs):
            tj = trajs[j]
            padded[j] = np.concatenate([tj, np.repeat(tj[-1:], max_T - len(tj), axis=0)], axis=0) if len(tj) < max_T else tj

        region_visitors: Dict[Tuple[int, int, int], set] = {}
        viol_pairs_dsafe: set = set()
        near_pairs_margin: set = set()
        near_thresh = max(6.25, 1.25 * d_safe)
        min_pred_d = float("inf")
        cpa_step = 0
        pred_violations = 0
        sens_steps = 0
        peak_conflict_uavs = 0

        for step_k in range(max_T):
            for j in range(self.num_uavs):
                p_k = padded[j][step_k]
                cell = (
                    int((float(p_k[0]) - x0) // cell_size),
                    int((float(p_k[1]) - y0) // cell_size),
                    int((float(p_k[2]) - z0) // cell_size),
                )
                region_visitors.setdefault(cell, set()).add(j)

            in_sens_k = False
            conflict_uavs_k: set = set()
            for i in range(self.num_uavs):
                pi_k = padded[i][step_k]
                for j in range(i + 1, self.num_uavs):
                    pj_k = padded[j][step_k]
                    d_disc = float(np.linalg.norm(pi_k - pj_k))
                    d_cont = (
                        self._closest_segment_pair_dist(
                            padded[i][step_k - 1], pi_k, padded[j][step_k - 1], pj_k
                        )
                        if step_k > 0
                        else d_disc
                    )
                    d_eff = min(d_disc, d_cont)
                    if d_eff < min_pred_d:
                        min_pred_d = d_eff
                        cpa_step = step_k
                    if d_disc < sens_r:
                        in_sens_k = True
                    if d_eff < d_safe:
                        pred_violations += 1
                        viol_pairs_dsafe.add((i, j))
                    if d_eff < near_thresh:
                        near_pairs_margin.add((i, j))
                        conflict_uavs_k.add(i)
                        conflict_uavs_k.add(j)
            if in_sens_k:
                sens_steps += 1
            if len(conflict_uavs_k) > peak_conflict_uavs and len(viol_pairs_dsafe) >= 1:
                peak_conflict_uavs = len(conflict_uavs_k)

        # Pure spatial minimum (ignoring time) and temporal arrival delta at spatial crossing
        spatial_min_d = float("inf")
        crossing_dt_s = 0.0
        for i in range(self.num_uavs):
            for j in range(i + 1, self.num_uavs):
                dmat = np.linalg.norm(trajs[i][:, None, :] - trajs[j][None, :, :], axis=2)
                ki, kj = divmod(int(np.argmin(dmat)), dmat.shape[1])
                smin = float(dmat[ki, kj])
                if smin < spatial_min_d:
                    spatial_min_d = smin
                    crossing_dt_s = abs(ki - kj) * dt

        min_pred_out = round(float(min_pred_d), 3) if math.isfinite(min_pred_d) else None
        spatial_out = round(float(spatial_min_d), 3) if math.isfinite(spatial_min_d) else None
        shared_regions = sum(1 for v in region_visitors.values() if len(v) >= 2)
        peer_sens_pct = 100.0 * float(sens_steps) / max(1, max_T)

        if len(viol_pairs_dsafe) >= 2 or (len(viol_pairs_dsafe) >= 1 and peak_conflict_uavs >= 3):
            difficulty = "high"
        elif len(viol_pairs_dsafe) >= 1 or (min_pred_out is not None and min_pred_d < near_thresh):
            difficulty = "medium"
        else:
            difficulty = "low"

        return {
            "interaction_difficulty": difficulty,
            "nominal_paths_valid": True,
            "failed_uavs": [],
            "predicted_conflicting_pairs": int(len(viol_pairs_dsafe)),
            "predicted_min_inter_uav_dist_m": min_pred_out,
            "predicted_safety_violations": int(pred_violations),
            "predicted_time_to_cpa_s": round(float(cpa_step * dt), 2),
            "predicted_shared_regions": int(shared_regions),
            "predicted_peer_sensing_pct": round(float(peer_sens_pct), 2),
            "predicted_simultaneous_conflict_uavs": int(peak_conflict_uavs),
            "predicted_spatial_min_dist_m": spatial_out,
            "predicted_crossing_time_gap_s": round(float(crossing_dt_s), 2),
            "predicted_near_miss_pairs": int(len(near_pairs_margin)),
        }

    def _get_observations(self) -> Dict[int, np.ndarray]:
        t_obs0 = time.perf_counter()
        rem_time = max(0.0, float(self.episode_length - self.current_step)) / max(1.0, float(self.episode_length))
        # Physically active UAVs under terminate_on_collision=False must remain visible to peers!
        if self.cfg.physics.terminate_on_collision:
            peer_alive = {j: not self.collided_uavs.get(j, False) for j in range(self.num_uavs)}
        else:
            peer_alive = {j: True for j in range(self.num_uavs)}
        scans = self._last_obs_scans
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
                peer_alive=peer_alive,
                precomputed_obs_scan=scans.get(j),
            )
            for j in range(self.num_uavs)
        }
        self.last_obs_build_ms = (time.perf_counter() - t_obs0) * 1000.0
        return out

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
