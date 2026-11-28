"""Analytical Continuous 3D Kinematic Projection Safety Filter.

Provides synchronized continuous swept safety filtering and independent post-filter
final collision verification against:
1. Finite-height cylindrical & spherical 3D obstacles (via `env.geometry`)
2. Continuous relative inter-UAV trajectory separation (`d_safe`)
3. Airspace geofence bounds containment
"""

from typing import Any, Dict, List, Sequence, Tuple
import numpy as np

from env.geometry import (
    NormalizedObstacle,
    check_segment_cylinder_3d,
    check_segment_sphere_3d,
    compute_min_obstacle_clearance_3d,
    normalize_obstacles,
    segment_intersects_any_obstacle_3d,
)


def compute_min_clearance(
    pos: np.ndarray,
    obstacles: Sequence[Any],
    margin: float = 2.0,
    default_if_empty: float = 50.0,
) -> float:
    """Computes continuous 3D surface clearance (d_surface - margin) across obstacles."""
    return compute_min_obstacle_clearance_3d(
        pos=pos,
        obstacles=obstacles,
        margin=margin,
        default_if_empty=default_if_empty,
    )


class SafetyFilter:
    """Continuous 3D Kinematic Projection Safety Filter with Post-Filter Verification."""

    def __init__(
        self,
        obstacles: Sequence[Any],
        d_safe: float = 5.0,
        obstacle_margin: float = 2.0,
        bounds: Tuple[float, float, float, float, float, float] = (0.0, 200.0, 0.0, 200.0, 0.0, 100.0),
    ):
        self.obstacles: List[Any] = list(obstacles)
        self.norm_obstacles: Tuple[NormalizedObstacle, ...] = normalize_obstacles(self.obstacles)
        self.d_safe = float(d_safe)
        self.obstacle_margin = float(obstacle_margin)
        self.bounds = tuple(float(b) for b in bounds)
        self.x_min, self.x_max, self.y_min, self.y_max, self.z_min, self.z_max = self.bounds
        self.last_stats: Dict[str, Any] = {
            "interventions": 0,
            "proposed_collisions": 0,
            "proposed_obstacle_collisions": 0,
            "proposed_peer_collisions": 0,
            "actual_collisions": 0,
            "actual_obstacle_collisions": 0,
            "actual_peer_collisions": 0,
            "min_obstacle_clearance": 50.0,
            "min_inter_uav_separation": 100.0,
            "safety_filter_verified": True,
        }

    def check_segment_cylinder_intersection(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        cx: float,
        cy: float,
        r: float,
        h: float,
        z_min: float = 0.0,
        z_max: float = None,
    ) -> Tuple[bool, float]:
        hz_max = float(h if z_max is None else z_max)
        return check_segment_cylinder_3d(
            p0, p1, cx, cy, r, z_min, hz_max, margin=self.obstacle_margin
        )

    def check_segment_sphere_intersection(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        cx: float,
        cy: float,
        cz: float,
        r: float,
    ) -> Tuple[bool, float]:
        return check_segment_sphere_3d(
            p0, p1, cx, cy, cz, r, margin=self.obstacle_margin
        )

    @staticmethod
    def _relative_trajectory_collision(
        start_a: np.ndarray,
        end_a: np.ndarray,
        start_b: np.ndarray,
        end_b: np.ndarray,
        min_separation: float,
    ) -> Tuple[bool, float]:
        """Checks whether simultaneous linear segments breach minimum 3D separation."""
        rel_start = np.asarray(start_a, dtype=np.float32) - np.asarray(start_b, dtype=np.float32)
        rel_delta = (
            (np.asarray(end_a, dtype=np.float32) - np.asarray(end_b, dtype=np.float32))
            - rel_start
        )
        delta_sq = float(np.dot(rel_delta, rel_delta))

        if delta_sq < 1e-12:
            return float(np.linalg.norm(rel_start)) < min_separation, 0.0

        t_closest = float(np.clip(-float(np.dot(rel_start, rel_delta)) / delta_sq, 0.0, 1.0))
        closest = rel_start + t_closest * rel_delta
        if float(np.linalg.norm(closest)) >= min_separation:
            return False, 1.0

        start_dist = float(np.linalg.norm(rel_start))
        if start_dist <= min_separation:
            return True, 0.0

        b_term = float(2.0 * np.dot(rel_start, rel_delta))
        c_term = float(np.dot(rel_start, rel_start) - min_separation ** 2)
        disc = b_term ** 2 - 4.0 * delta_sq * c_term
        if disc <= 0.0:
            return True, t_closest
        t_entry = (-b_term - np.sqrt(disc)) / (2.0 * delta_sq)
        return True, float(np.clip(t_entry, 0.0, 1.0))

    def _project_from_obstacle(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        obs: NormalizedObstacle,
        t_entry: float,
    ) -> np.ndarray:
        """Stops at first intersection ray or pushes outward from p0 without wall tunneling."""
        eff_r = obs.radius + self.obstacle_margin
        if t_entry > 0.0:
            safe_t = max(0.0, t_entry - 0.02)
            p_safe = (p0 + safe_t * (p1 - p0)).astype(np.float32)
        else:
            p_safe = np.copy(p0)

        if obs.kind == "sphere":
            center = np.array([obs.cx, obs.cy, obs.cz], dtype=np.float32)
            diff = p_safe - center
            dist = float(np.linalg.norm(diff))
            if dist < eff_r:
                n_out = (diff / dist) if dist > 1e-4 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
                p_safe = (center + n_out * (eff_r + 0.05)).astype(np.float32)
            return p_safe

        c_xy = np.array([obs.cx, obs.cy], dtype=np.float32)
        d_out = p_safe[:2] - c_xy
        dist_out = float(np.linalg.norm(d_out))
        eff_z_max = obs.z_max + self.obstacle_margin
        dist_to_top = eff_z_max - float(p_safe[2])
        if 0.0 <= dist_to_top < max(0.5, eff_r - dist_out) and (eff_z_max + 0.05) <= self.z_max:
            p_safe[2] = eff_z_max + 0.05
        elif dist_out < eff_r:
            n_out = (d_out / dist_out) if dist_out > 1e-4 else np.array([1.0, 0.0], dtype=np.float32)
            p_safe[:2] = c_xy + n_out * (eff_r + 0.05)
        return p_safe

    def verify_final_positions(
        self,
        final_positions: Dict[int, np.ndarray],
        start_positions: Dict[int, np.ndarray],
    ) -> Dict[str, Any]:
        """Independent final continuous collision verification across all UAVs and pairs."""
        uav_ids = sorted(final_positions.keys())
        obs_cols = 0
        peer_cols = 0
        tol_margin = max(0.0, self.obstacle_margin - 1e-2)

        for j in uav_ids:
            p0 = np.asarray(start_positions[j], dtype=np.float32)
            pf = np.asarray(final_positions[j], dtype=np.float32)
            if segment_intersects_any_obstacle_3d(p0, pf, self.norm_obstacles, margin=tol_margin):
                obs_cols += 1

        min_peer_sep = 100.0
        for idx_a in range(len(uav_ids)):
            ja = uav_ids[idx_a]
            for idx_b in range(idx_a + 1, len(uav_ids)):
                jb = uav_ids[idx_b]
                d_ab = float(np.linalg.norm(final_positions[ja] - final_positions[jb]))
                if d_ab < min_peer_sep:
                    min_peer_sep = d_ab
                collides, _ = self._relative_trajectory_collision(
                    start_positions[ja],
                    final_positions[ja],
                    start_positions[jb],
                    final_positions[jb],
                    max(0.0, self.d_safe - 1e-2),
                )
                if collides:
                    peer_cols += 1

        min_obs_clear = min(
            (compute_min_obstacle_clearance_3d(final_positions[j], self.norm_obstacles, margin=0.0, default_if_empty=50.0) for j in uav_ids),
            default=50.0,
        )
        return {
            "actual_obstacle_collisions": obs_cols,
            "actual_peer_collisions": peer_cols,
            "actual_collisions": obs_cols + peer_cols,
            "min_obstacle_clearance": float(min_obs_clear),
            "min_inter_uav_separation": float(min_peer_sep),
            "safety_filter_verified": bool(obs_cols == 0 and peer_cols == 0),
        }

    def filter_trajectories(
        self,
        proposed_positions: Dict[int, np.ndarray],
        current_positions: Dict[int, np.ndarray],
        enable_filter: bool = True,
    ) -> Tuple[Dict[int, np.ndarray], int]:
        """Filters simultaneous UAV step displacements and runs independent final verification."""
        uav_ids = sorted(proposed_positions.keys())
        filtered: Dict[int, np.ndarray] = {
            j: np.asarray(proposed_positions[j], dtype=np.float32).copy() for j in uav_ids
        }
        interventions = 0
        proposed_obs_cols = 0
        proposed_peer_cols = 0

        for j in uav_ids:
            p0 = np.asarray(current_positions[j], dtype=np.float32)
            p1 = np.asarray(proposed_positions[j], dtype=np.float32)
            if segment_intersects_any_obstacle_3d(p0, p1, self.norm_obstacles, margin=self.obstacle_margin):
                proposed_obs_cols += 1

        for idx_a in range(len(uav_ids)):
            ja = uav_ids[idx_a]
            for idx_b in range(idx_a + 1, len(uav_ids)):
                jb = uav_ids[idx_b]
                collides, _ = self._relative_trajectory_collision(
                    current_positions[ja],
                    proposed_positions[ja],
                    current_positions[jb],
                    proposed_positions[jb],
                    self.d_safe,
                )
                if collides:
                    proposed_peer_cols += 1

        if enable_filter:
            for _ in range(3):
                any_obs_interv = False
                for j in uav_ids:
                    p0 = np.asarray(current_positions[j], dtype=np.float32)
                    p1 = filtered[j]
                    for obs in self.norm_obstacles:
                        if obs.kind == "sphere":
                            hit, t_entry = check_segment_sphere_3d(
                                p0, p1, obs.cx, obs.cy, obs.cz, obs.radius, margin=self.obstacle_margin
                            )
                        else:
                            hit, t_entry = check_segment_cylinder_3d(
                                p0, p1, obs.cx, obs.cy, obs.radius, obs.z_min, obs.z_max, margin=self.obstacle_margin
                            )
                        if hit:
                            interventions += 1
                            any_obs_interv = True
                            p_safe = self._project_from_obstacle(p0, p1, obs, t_entry)
                            filtered[j] = p_safe
                            p1 = p_safe
                if not any_obs_interv:
                    break

            for j in uav_ids:
                filtered[j][0] = np.clip(filtered[j][0], self.x_min, self.x_max)
                filtered[j][1] = np.clip(filtered[j][1], self.y_min, self.y_max)
                filtered[j][2] = np.clip(filtered[j][2], self.z_min, self.z_max)

            for _ in range(3):
                any_peer_interv = False
                for idx_a in range(len(uav_ids)):
                    ja = uav_ids[idx_a]
                    for idx_b in range(idx_a + 1, len(uav_ids)):
                        jb = uav_ids[idx_b]
                        collides, t_entry = self._relative_trajectory_collision(
                            current_positions[ja],
                            filtered[ja],
                            current_positions[jb],
                            filtered[jb],
                            self.d_safe,
                        )
                        if not collides:
                            continue
                        interventions += 1
                        any_peer_interv = True
                        initial_sep = float(np.linalg.norm(current_positions[ja] - current_positions[jb]))
                        if initial_sep >= self.d_safe - 1e-6:
                            safe_t = max(0.0, t_entry - 1e-3)
                            filtered[ja] = current_positions[ja] + safe_t * (filtered[ja] - current_positions[ja])
                            filtered[jb] = current_positions[jb] + safe_t * (filtered[jb] - current_positions[jb])
                        else:
                            pa, pb = filtered[ja], filtered[jb]
                            end_sep = float(np.linalg.norm(pa - pb))
                            if end_sep > 1e-6:
                                direction = (pa - pb) / end_sep
                            else:
                                init_dir = current_positions[ja] - current_positions[jb]
                                init_norm = float(np.linalg.norm(init_dir))
                                direction = (
                                    init_dir / init_norm
                                    if init_norm > 1e-6
                                    else np.array([1.0, 0.0, 0.0], dtype=np.float32)
                                )
                            midpoint = 0.5 * (pa + pb)
                            filtered[ja] = midpoint + 0.5 * self.d_safe * direction
                            filtered[jb] = midpoint - 0.5 * self.d_safe * direction
                if not any_peer_interv:
                    break

        for j in uav_ids:
            filtered[j][0] = np.clip(filtered[j][0], self.x_min, self.x_max)
            filtered[j][1] = np.clip(filtered[j][1], self.y_min, self.y_max)
            filtered[j][2] = np.clip(filtered[j][2], self.z_min, self.z_max)

        final_check = self.verify_final_positions(filtered, current_positions)
        self.last_stats = {
            "interventions": interventions,
            "proposed_obstacle_collisions": proposed_obs_cols,
            "proposed_peer_collisions": proposed_peer_cols,
            "proposed_collisions": proposed_obs_cols + proposed_peer_cols,
            **final_check,
        }
        return filtered, interventions

    def filter_trajectories_with_stats(
        self,
        proposed_positions: Dict[int, np.ndarray],
        current_positions: Dict[int, np.ndarray],
        enable_filter: bool = True,
    ) -> Tuple[Dict[int, np.ndarray], int, Dict[str, Any]]:
        filtered, interventions = self.filter_trajectories(
            proposed_positions, current_positions, enable_filter=enable_filter
        )
        return filtered, interventions, self.last_stats
