"""3D Optimal Reciprocal Collision Avoidance (ORCA) Cooperative Navigation Baseline.

Implements global 3D A* + Pure Pursuit preferred velocity generation paired
with pairwise 3D Reciprocal Velocity Obstacle (ORCA) half-plane constraints
solved via iterative 3D active-set linear projection, outputting normalized
movement actions in [-1, 1]^3 compatible with `MultiUAVEnv`.
"""

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from env.geometry import (
    normalize_obstacles,
    obstacle_surface_distance_and_vector_3d,
)
from models.astar import AStarBaseline


def _project_half_planes_3d(
    planes: List[Tuple[np.ndarray, np.ndarray]],
    num_eval: int,
    max_speed: float,
    v_pref: np.ndarray,
) -> np.ndarray:
    """Solves 3D ORCA minimum-deviation velocity under linear half-planes (p_i, n_i) and ||v|| <= max_speed."""
    v = np.asarray(v_pref, dtype=np.float32).copy()
    v_norm = float(np.linalg.norm(v))
    if v_norm > max_speed and v_norm > 1e-8:
        v = v * (max_speed / v_norm)

    for i in range(num_eval):
        point, normal = planes[i]
        if float(np.dot(normal, point - v)) > 0.0:
            # Project v_pref orthogonally onto half-plane {v : (v - p_i).n_i >= 0} inside sphere max_speed
            dot_p = float(np.dot(point - v_pref, normal))
            proj = v_pref + dot_p * normal
            p_norm = float(np.linalg.norm(proj))
            if p_norm > max_speed and p_norm > 1e-8:
                proj = proj * (max_speed / p_norm)

            # Verify feasibility against earlier constraints 0..i-1 cleanly; nudge along feasible intersection if violated
            feasible = True
            for k in range(i):
                pk, nk = planes[k]
                if float(np.dot(nk, pk - proj)) > 1e-4:
                    feasible = False
                    break

            if feasible:
                v = proj
            else:
                # Robust sequential projection over active violated planes (prevents deadlock when tightly constrained)
                cand = v.copy()
                for _ in range(3):
                    for k in range(i + 1):
                        pk, nk = planes[k]
                        viol = float(np.dot(nk, pk - cand))
                        if viol > 0.0:
                            cand = cand + (viol + 1e-3) * nk
                    c_norm = float(np.linalg.norm(cand))
                    if c_norm > max_speed and c_norm > 1e-8:
                        cand = cand * (max_speed / c_norm)
                v = cand

    v_norm = float(np.linalg.norm(v))
    if v_norm > max_speed and v_norm > 1e-8:
        v = v * (max_speed / v_norm)
    return v.astype(np.float32)


class ORCANavigator:
    """3D Reciprocal Velocity Obstacle / ORCA local cooperative controller."""

    def __init__(
        self,
        obstacles: Sequence[Any],
        d_safe: float = 5.0,
        obstacle_margin: float = 2.0,
        sensing_radius: float = 25.0,
        v_max: float = 5.0,
        delta_t: float = 0.5,
        time_horizon: float = 3.0,
        time_horizon_obs: float = 2.0,
    ):
        self.norm_obstacles = normalize_obstacles(obstacles)
        self.d_safe = float(d_safe)
        self.obstacle_margin = float(obstacle_margin)
        self.sensing_radius = float(sensing_radius)
        self.v_max = float(v_max)
        self.delta_t = float(delta_t)
        self.time_horizon = max(delta_t, float(time_horizon))
        self.time_horizon_obs = max(delta_t, float(time_horizon_obs))

    def update_obstacles(self, obstacles: Sequence[Any]) -> None:
        self.norm_obstacles = normalize_obstacles(obstacles)

    def compute_velocity(
        self,
        uav_id: int,
        pos: np.ndarray,
        vel: np.ndarray,
        v_pref: np.ndarray,
        peer_positions: Dict[int, np.ndarray],
        peer_velocities: Dict[int, np.ndarray],
        peer_arrived: Optional[Dict[int, bool]] = None,
    ) -> np.ndarray:
        planes: List[Tuple[np.ndarray, np.ndarray]] = []
        inv_tau_obs = 1.0 / self.time_horizon_obs

        # 1. Static obstacle velocity-boundary half-planes within sensing radius
        for obs in self.norm_obstacles:
            d_surf, vec_to_surf = obstacle_surface_distance_and_vector_3d(
                pos, obs, margin=self.obstacle_margin + 0.5
            )
            if d_surf > self.sensing_radius:
                continue
            v_norm = float(np.linalg.norm(vec_to_surf))
            n_out = (-vec_to_surf / v_norm).astype(np.float32) if v_norm > 1e-4 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
            # Linear boundary constraint: v . n_out >= -max(0, d_surf) / tau_obs (pushes outward if penetrating)
            min_normal_speed = -d_surf * inv_tau_obs if d_surf >= 0.0 else (-d_surf / self.delta_t)
            planes.append((n_out * float(min_normal_speed), n_out))

        # 2. Pairwise 3D ORCA constraints against visible peer UAVs
        comb_radius = self.d_safe + 0.5
        inv_tau = 1.0 / self.time_horizon
        for pid, p_other in peer_positions.items():
            if pid == uav_id:
                continue
            rel_pos = np.asarray(p_other, dtype=np.float32) - np.asarray(pos, dtype=np.float32)
            dist = float(np.linalg.norm(rel_pos))
            if dist > self.sensing_radius:
                continue

            v_other = np.asarray(peer_velocities.get(pid, np.zeros(3)), dtype=np.float32)
            rel_vel = np.asarray(vel, dtype=np.float32) - v_other

            dist_sq = float(np.dot(rel_pos, rel_pos))
            comb_r_sq = comb_radius * comb_radius

            if dist_sq > comb_r_sq:
                w = rel_vel - inv_tau * rel_pos
                w_len_sq = float(np.dot(w, w))
                dot_wp = float(np.dot(w, rel_pos))
                if dot_wp < 0.0 and (dot_wp * dot_wp) > comb_r_sq * w_len_sq:
                    # Project onto cut-off sphere
                    w_len = math.sqrt(max(1e-8, w_len_sq))
                    unit_w = w / w_len
                    normal = unit_w
                    u = (comb_radius * inv_tau - w_len) * unit_w
                else:
                    # Project onto velocity obstacle cone legs
                    leg = math.sqrt(max(1e-8, dist_sq - comb_r_sq))
                    # Closest direction perpendicular to rel_pos in plane spanned by rel_pos and w
                    proj_perp = w - (dot_wp / max(1e-8, dist_sq)) * rel_pos
                    perp_len = float(np.linalg.norm(proj_perp))
                    if perp_len > 1e-6:
                        perp_dir = proj_perp / perp_len
                        # Tangent cone outward normal in (rel_pos, perp_dir) plane
                        sin_a = comb_radius / math.sqrt(dist_sq)
                        cos_a = leg / math.sqrt(dist_sq)
                        dir_ray = (cos_a * (-rel_pos / math.sqrt(dist_sq))) + (sin_a * perp_dir)
                        # Outward normal perpendicular to dir_ray
                        normal = (sin_a * (-rel_pos / math.sqrt(dist_sq)) - cos_a * perp_dir).astype(np.float32)
                        n_len = float(np.linalg.norm(normal))
                        if n_len > 1e-6:
                            normal = normal / n_len
                        u = float(np.dot(normal, (-rel_vel))) * normal if float(np.dot(normal, rel_vel)) < 0 else np.zeros(3, dtype=np.float32)
                    else:
                        normal = (-rel_pos / max(1e-4, dist)).astype(np.float32)
                        u = np.zeros(3, dtype=np.float32)
            else:
                # Collision state: push apart cleanly within one step
                inv_step = 1.0 / max(0.1, self.delta_t)
                w = rel_vel - inv_step * rel_pos
                w_len = float(np.linalg.norm(w))
                if w_len > 1e-6:
                    normal = (w / w_len).astype(np.float32)
                else:
                    normal = (-rel_pos / max(1e-4, dist)).astype(np.float32) if dist > 1e-4 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
                u = (comb_radius * inv_step - w_len) * normal

            # Responsibility sharing: 1.0 if peer is already at goal & stationary, 0.5 otherwise
            other_stopped = bool(peer_arrived.get(pid, False)) if peer_arrived is not None else False
            share = 1.0 if other_stopped else 0.5
            point = (np.asarray(vel, dtype=np.float32) + share * u).astype(np.float32)
            planes.append((point, normal))

        if not planes:
            v_out = np.asarray(v_pref, dtype=np.float32)
            vn = float(np.linalg.norm(v_out))
            if vn > self.v_max and vn > 1e-8:
                v_out = v_out * (self.v_max / vn)
            return v_out

        return _project_half_planes_3d(planes, len(planes), self.v_max, np.asarray(v_pref, dtype=np.float32))


class AStarORCABaseline(AStarBaseline):
    """Strong Classical Cooperative Navigation Baseline: 3D A* + Pure Pursuit + ORCA."""

    def __init__(
        self,
        env: Optional[Any] = None,
        obstacles: Optional[list] = None,
        bounds: Tuple[float, float, float, float, float, float] = (0.0, 200.0, 0.0, 200.0, 0.0, 100.0),
        grid_res: float = 5.0,
        d_safe: float = 5.0,
        obstacle_margin: float = 2.0,
    ):
        self.orca: Optional[ORCANavigator] = None
        super().__init__(
            env=env,
            obstacles=obstacles,
            bounds=bounds,
            grid_res=grid_res,
            d_safe=d_safe,
            obstacle_margin=obstacle_margin,
            planner_type="astar",
        )

    def reset(self) -> None:
        super().reset()
        if self.env is not None:
            p_cfg = self.env.cfg.physics
            obs_list = list(getattr(self.env, "active_obstacles", self.env.cfg.airspace.obstacles))
            self.orca = ORCANavigator(
                obstacles=obs_list,
                d_safe=p_cfg.d_safe,
                obstacle_margin=p_cfg.obstacle_margin,
                sensing_radius=self.env.cfg.perception.sensing_radius,
                v_max=p_cfg.v_max,
                delta_t=p_cfg.delta_t,
            )

    def select_actions(self, obs_dict: Dict[int, np.ndarray]) -> Dict[int, np.ndarray]:
        pref_actions = super().select_actions(obs_dict)
        if self.orca is None:
            self.reset()
        p_cfg = self.env.cfg.physics
        v_max = max(1e-6, float(p_cfg.v_max))

        out: Dict[int, np.ndarray] = {}
        for j in range(self.env.num_uavs):
            if p_cfg.stop_on_arrival and self.env.arrived_flags.get(j, False):
                out[j] = np.zeros(3, dtype=np.float32)
                continue
            v_pref = np.asarray(pref_actions[j], dtype=np.float32) * v_max
            v_safe = self.orca.compute_velocity(
                uav_id=j,
                pos=self.env.positions[j],
                vel=self.env.velocities[j],
                v_pref=v_pref,
                peer_positions=self.env.positions,
                peer_velocities=self.env.velocities,
                peer_arrived=self.env.arrived_flags,
            )
            out[j] = np.clip(v_safe / v_max, -1.0, 1.0).astype(np.float32)
        return out
