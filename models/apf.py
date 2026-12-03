"""Sequential Adaptive Potential Field (SAPF / APF) 3D Navigation Baseline.

Navigation-only implementation supporting finite-height cylindrical obstacles and
3D spherical obstacles via shared `env.geometry` continuous signed-distance queries,
tangential vortex circulation to mitigate local minima, and dynamic inter-UAV
repulsive separation. Zero MEC / offloading dependencies.
"""

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from env.geometry import (
    NormalizedObstacle,
    compute_min_obstacle_clearance_3d,
    normalize_obstacles,
    obstacle_surface_distance_and_vector_3d,
)
from env.safety_filter import SafetyFilter, compute_min_clearance


class SAPFNavigator:
    """3D Artificial Potential Field navigator with tangential circulation & peer separation."""

    def __init__(
        self,
        obstacles: Sequence[Any],
        k_att: float = 1.2,
        k_rep: float = 80.0,
        k_tangent: float = 45.0,
        k_peer: float = 40.0,
        d_0: float = 25.0,
        d_safe: float = 5.0,
        obstacle_margin: float = 2.0,
        v_max: float = 5.0,
    ):
        self.obstacles: List[Any] = list(obstacles)
        self.norm_obstacles: Tuple[NormalizedObstacle, ...] = normalize_obstacles(self.obstacles)
        self.k_att = float(k_att)
        self.k_rep = float(k_rep)
        self.k_tangent = float(k_tangent)
        self.k_peer = float(k_peer)
        self.d_0 = float(d_0)
        self.d_safe = float(d_safe)
        self.obstacle_margin = float(obstacle_margin)
        self.eff_margin = (self.d_safe / 2.0) + self.obstacle_margin
        self.v_max = float(v_max)

    def update_obstacles(self, obstacles: Sequence[Any]) -> None:
        self.obstacles = list(obstacles)
        self.norm_obstacles = normalize_obstacles(self.obstacles)

    def compute_force(
        self,
        uav_id: int,
        pos: np.ndarray,
        goal: np.ndarray,
        peer_positions: Dict[int, np.ndarray],
    ) -> Tuple[np.ndarray, float]:
        """Computes 3D attractive + repulsive + tangential circulation + peer forces."""
        pos = np.asarray(pos, dtype=np.float32)
        goal = np.asarray(goal, dtype=np.float32)

        vec_goal = goal - pos
        d_goal = float(np.linalg.norm(vec_goal))
        if d_goal > 1e-4:
            u_goal = vec_goal / d_goal
            # Maintain non-vanishing attraction through reach_tolerance (avoid asymptotic Zeno stall > 2.0 m)
            scale_att = float(np.clip(d_goal / 5.0, 0.25, 1.0))
            f_att = self.k_att * u_goal * min(d_goal, 12.0) * scale_att
        else:
            f_att = np.zeros(3, dtype=np.float32)

        f_rep = np.zeros(3, dtype=np.float32)
        min_clearance = 50.0

        for obs in self.norm_obstacles:
            d_surf, vec_to_surf = obstacle_surface_distance_and_vector_3d(
                pos, obs, margin=self.eff_margin
            )
            if d_surf < min_clearance:
                min_clearance = d_surf

            if d_surf < self.d_0:
                v_norm = float(np.linalg.norm(vec_to_surf))
                if v_norm > 1e-4:
                    # vec_to_surf points from pos toward surface; repulsion pushes away (-vec)
                    n_out = (-vec_to_surf / v_norm).astype(np.float32)
                else:
                    n_out = np.array([1.0, 0.0, 0.0], dtype=np.float32)

                d_eff = max(0.5, float(d_surf))
                rep_mag = self.k_rep * (1.0 / d_eff - 1.0 / self.d_0) * (1.0 / (d_eff ** 2))
                f_rep += rep_mag * n_out

                # Tangential circulation in XY around obstacle toward goal
                xy_norm = float(np.hypot(n_out[0], n_out[1]))
                if xy_norm > 1e-4:
                    n_xy = np.array([n_out[0] / xy_norm, n_out[1] / xy_norm], dtype=np.float32)
                    n_perp = np.array([-n_xy[1], n_xy[0]], dtype=np.float32)
                    if float(np.dot(n_perp, vec_goal[:2])) < 0.0:
                        n_perp = -n_perp
                    f_rep[:2] += self.k_tangent * (1.0 / d_eff) * n_perp

                # Gentle upward climb assist near finite obstacle tops
                if obs.kind == "cylinder" and pos[2] > (obs.z_max - 10.0):
                    f_rep[2] += 5.0 * (1.0 / d_eff)
                elif obs.kind == "sphere" and pos[2] >= obs.cz:
                    f_rep[2] += 4.0 * (1.0 / d_eff)

        f_peer = np.zeros(3, dtype=np.float32)
        peer_range = self.d_safe * 1.8
        for other_id, other_pos in peer_positions.items():
            if other_id != uav_id:
                other_arr = np.asarray(other_pos, dtype=np.float32)
                diff = pos - other_arr
                d_p = float(np.linalg.norm(diff))
                if d_p < peer_range:
                    d_p_eff = max(0.5, d_p)
                    u_p = diff / d_p_eff if d_p > 1e-4 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
                    f_peer += (
                        self.k_peer
                        * (1.0 / d_p_eff - 1.0 / peer_range)
                        * (1.0 / (d_p_eff ** 2))
                        * u_p
                    )

        f_net = (f_att + f_rep + f_peer).astype(np.float32)
        return f_net, float(min_clearance)


class SAPFBaseline:
    """Multi-UAV Sequential Adaptive Potential Field (SAPF) navigation baseline."""

    def __init__(
        self,
        env: Optional[Any] = None,
        obstacles: Optional[Sequence[Any]] = None,
        k_att: float = 1.2,
        k_rep: float = 80.0,
        k_tangent: float = 45.0,
        k_peer: float = 40.0,
        d_0: float = 25.0,
        d_safe: float = 5.0,
        obstacle_margin: float = 2.0,
        v_max: float = 5.0,
        bounds: Tuple[float, float, float, float, float, float] = (0.0, 200.0, 0.0, 200.0, 0.0, 100.0),
    ):
        self.env = env
        self.bounds = bounds
        self.k_att = float(k_att)
        self.k_rep = float(k_rep)
        self.k_tangent = float(k_tangent)
        self.k_peer = float(k_peer)
        self.d_0 = float(d_0)
        self.d_safe = float(d_safe)
        self.obstacle_margin = float(obstacle_margin)
        self.v_max = float(v_max)

        if env is not None:
            raw_obs = list(getattr(env, "active_obstacles", env.cfg.airspace.obstacles))
            self.bounds = tuple(env.bounds)
            self.d_safe = float(env.cfg.physics.d_safe)
            self.obstacle_margin = float(env.cfg.physics.obstacle_margin)
            self.v_max = float(env.cfg.physics.v_max)
        else:
            raw_obs = list(obstacles or [])

        self.navigator = SAPFNavigator(
            obstacles=raw_obs,
            k_att=self.k_att,
            k_rep=self.k_rep,
            k_tangent=self.k_tangent,
            k_peer=self.k_peer,
            d_0=self.d_0,
            d_safe=self.d_safe,
            obstacle_margin=self.obstacle_margin,
            v_max=self.v_max,
        )
        self.planning_times: Dict[int, float] = {}

    def reset(self, seed: Optional[int] = None) -> None:
        self.planning_times = {}
        if self.env is not None:
            self.bounds = tuple(self.env.bounds)
            self.navigator.update_obstacles(getattr(self.env, "active_obstacles", self.env.cfg.airspace.obstacles))

    def select_actions(self, obs_dict: Dict[int, np.ndarray]) -> Dict[int, np.ndarray]:
        if self.env is not None:
            current_obs = getattr(self.env, "active_obstacles", self.env.cfg.airspace.obstacles)
            if len(current_obs) != len(self.navigator.obstacles) or current_obs is not self.navigator.obstacles:
                self.navigator.update_obstacles(current_obs)

        actions: Dict[int, np.ndarray] = {}
        p_cfg = self.env.cfg.physics
        max_disp = p_cfg.v_max * p_cfg.delta_t
        peer_positions = {
            k: self.env.positions[k]
            for k in range(self.env.num_uavs)
        }

        for j in range(self.env.num_uavs):
            t0 = time.perf_counter()
            pos = self.env.positions[j]
            goal = self.env.stations[j]

            f_net, _ = self.navigator.compute_force(
                uav_id=j,
                pos=pos,
                goal=goal,
                peer_positions=peer_positions,
            )
            self.planning_times[j] = (time.perf_counter() - t0) * 1000.0

            d_final = float(np.linalg.norm(goal - pos))
            arrived = self.env.arrived_flags.get(j, False)
            if (p_cfg.stop_on_arrival and arrived) or d_final <= p_cfg.reach_tolerance:
                norm_act = np.zeros(3, dtype=np.float32)
            else:
                f_norm = float(np.linalg.norm(f_net))
                if f_norm > 1e-4:
                    speed_cmd = min(f_norm, p_cfg.v_max)
                    if d_final < 2.0 * p_cfg.v_max * p_cfg.delta_t:
                        speed_cmd = min(speed_cmd, max(0.5, d_final / max(1e-4, p_cfg.delta_t * 2.0)))
                    v_des = (f_net / f_norm) * speed_cmd
                    norm_act = np.clip(v_des / max(1e-6, p_cfg.v_max), -1.0, 1.0).astype(np.float32)
                else:
                    norm_act = np.zeros(3, dtype=np.float32)

            actions[j] = norm_act

        return actions

    def simulate_trajectory(
        self,
        start: np.ndarray,
        target: np.ndarray,
        obstacles: Optional[Sequence[Any]] = None,
        bounds: Optional[Tuple[float, float, float, float, float, float]] = None,
        d_safe: float = 5.0,
        obstacle_margin: float = 2.0,
        v_max: float = 5.0,
        delta_t: float = 0.5,
        reach_tolerance: float = 2.0,
        max_steps: int = 160,
    ) -> Dict[str, Any]:
        """Single-UAV SAPF rollout helper (for diagnostic unit verification)."""
        start = np.asarray(start, dtype=np.float32)
        target = np.asarray(target, dtype=np.float32)
        use_bounds = bounds or self.bounds
        use_obstacles = list(obstacles) if obstacles is not None else self.navigator.obstacles

        nav = SAPFNavigator(
            obstacles=use_obstacles,
            k_att=self.k_att,
            k_rep=self.k_rep,
            k_tangent=self.k_tangent,
            d_0=self.d_0,
            d_safe=d_safe,
            obstacle_margin=obstacle_margin,
            v_max=v_max,
        )
        safety = SafetyFilter(
            obstacles=use_obstacles,
            d_safe=d_safe,
            obstacle_margin=obstacle_margin,
            bounds=use_bounds,
        )

        curr_pos = np.copy(start)
        path_coords = [curr_pos.tolist()]
        status = "TIMEOUT"
        t0 = time.perf_counter()

        for _ in range(max_steps):
            d_target = float(np.linalg.norm(curr_pos - target))
            if d_target <= reach_tolerance:
                status = "GOAL_REACHED"
                break

            f_net, _ = nav.compute_force(0, curr_pos, target, {})
            f_norm = float(np.linalg.norm(f_net))
            u_applied = (f_net / f_norm) * min(f_norm, v_max) if f_norm > 1e-4 else np.zeros(3, dtype=np.float32)

            if d_target < v_max * delta_t:
                max_speed = max(0.5, d_target / delta_t)
                mag = float(np.linalg.norm(u_applied))
                if mag > max_speed and mag > 1e-6:
                    u_applied = u_applied * (max_speed / mag)

            proposed_pos = curr_pos + u_applied * delta_t
            safe_dict, _ = safety.filter_trajectories({0: proposed_pos}, {0: curr_pos}, enable_filter=True)
            curr_pos = safe_dict[0]
            path_coords.append(curr_pos.tolist())

            if float(np.linalg.norm(curr_pos - target)) <= reach_tolerance:
                status = "GOAL_REACHED"
                break

        t_plan = (time.perf_counter() - t0) * 1000.0
        p_arr = np.array(path_coords, dtype=np.float32)
        total_len = float(np.sum(np.linalg.norm(np.diff(p_arr, axis=0), axis=1))) if len(p_arr) > 1 else 0.0
        min_overall = min((compute_min_clearance(p, use_obstacles, obstacle_margin) for p in p_arr), default=50.0)
        return {
            "status": status,
            "planner": "sapf",
            "path": path_coords,
            "explored_nodes": [],
            "total_path_length": round(total_len, 2),
            "planning_time_ms": round(t_plan, 2),
            "min_clearance": round(float(min_overall), 2),
            "steps_count": len(path_coords) - 1,
        }
