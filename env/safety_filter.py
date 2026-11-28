"""Analytical Continuous 3D Kinematic Projection Safety Filter.

Provides synchronized continuous swept safety filtering and independent post-filter
final collision and kinematic constraint verification against:
1. Finite-height cylindrical & spherical 3D obstacles (via `env.geometry`)
2. Continuous relative inter-UAV trajectory separation (`d_safe`)
3. Airspace geofence bounds containment
4. Physical vs safety-margin collision classification & post-filter v_max / a_max checks
"""

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from env.geometry import (
    NormalizedObstacle,
    ObstacleTable,
    check_segment_cylinder_3d,
    check_segment_sphere_3d,
    compile_obstacle_table,
    compute_min_obstacle_clearance_3d,
    segment_intersects_any_obstacle_3d,
    segment_min_obstacle_clearance_3d,
    segment_to_segment_min_distance_3d,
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
        physical_peer_diam: float = 1.0,
    ):
        self.obs_table: ObstacleTable = compile_obstacle_table(obstacles)
        self.norm_obstacles: Tuple[NormalizedObstacle, ...] = self.obs_table.obstacles
        self.obstacles: Sequence[Any] = obstacles if not isinstance(obstacles, ObstacleTable) else self.norm_obstacles
        self.d_safe = float(d_safe)
        self.obstacle_margin = float(obstacle_margin)
        self.physical_peer_diam = float(physical_peer_diam)
        self.bounds = tuple(float(b) for b in bounds)
        self.x_min, self.x_max, self.y_min, self.y_max, self.z_min, self.z_max = self.bounds
        self.last_stats: Dict[str, Any] = {
            "interventions": 0,
            "proposed_collisions": 0,
            "proposed_obstacle_collisions": 0,
            "proposed_peer_collisions": 0,
            "prevented_collisions": 0,
            "prevented_obstacle_collisions": 0,
            "prevented_peer_collisions": 0,
            "physical_collisions": 0,
            "physical_obstacle_collisions": 0,
            "physical_peer_collisions": 0,
            "safety_margin_violations": 0,
            "obstacle_margin_violations": 0,
            "peer_margin_violations": 0,
            "actual_collisions": 0,
            "actual_obstacle_collisions": 0,
            "actual_peer_collisions": 0,
            "min_obstacle_clearance": 50.0,
            "min_inter_uav_separation": 100.0,
            "velocity_limit_violations": 0,
            "acceleration_limit_violations": 0,
            "emergency_braking_events": 0,
            "max_executed_speed": 0.0,
            "max_executed_accel": 0.0,
            "kinematic_limits_verified": True,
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
        z_max: Optional[float] = None,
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
        r0x = float(start_a[0]) - float(start_b[0])
        r0y = float(start_a[1]) - float(start_b[1])
        r0z = float(start_a[2]) - float(start_b[2])
        drx = (float(end_a[0]) - float(end_b[0])) - r0x
        dry = (float(end_a[1]) - float(end_b[1])) - r0y
        drz = (float(end_a[2]) - float(end_b[2])) - r0z
        delta_sq = drx * drx + dry * dry + drz * drz

        if delta_sq < 1e-12:
            d0 = math.sqrt(r0x * r0x + r0y * r0y + r0z * r0z)
            return d0 < min_separation, 0.0

        dot_rd = r0x * drx + r0y * dry + r0z * drz
        t_closest = -dot_rd / delta_sq
        if t_closest < 0.0:
            t_closest = 0.0
        elif t_closest > 1.0:
            t_closest = 1.0

        cx = r0x + t_closest * drx
        cy = r0y + t_closest * dry
        cz = r0z + t_closest * drz
        if (cx * cx + cy * cy + cz * cz) >= (min_separation * min_separation):
            return False, 1.0

        start_sq = r0x * r0x + r0y * r0y + r0z * r0z
        if start_sq <= min_separation * min_separation:
            return True, 0.0

        b_term = 2.0 * dot_rd
        c_term = start_sq - (min_separation * min_separation)
        disc = b_term * b_term - 4.0 * delta_sq * c_term
        if disc <= 0.0:
            return True, float(t_closest)
        t_entry = (-b_term - math.sqrt(disc)) / (2.0 * delta_sq)
        if t_entry < 0.0:
            t_entry = 0.0
        elif t_entry > 1.0:
            t_entry = 1.0
        return True, float(t_entry)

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
        prev_velocities: Optional[Dict[int, np.ndarray]] = None,
        v_max: Optional[float] = None,
        a_max: Optional[float] = None,
        delta_t: Optional[float] = None,
        proposed_obstacle_collisions: int = 0,
        proposed_peer_collisions: int = 0,
        interventions: int = 0,
    ) -> Dict[str, Any]:
        """Independent continuous collision, clearance, and post-filter kinematic verification."""
        uav_ids = sorted(final_positions.keys())
        obs_margin_viols = 0
        phys_obs_cols = 0
        peer_margin_viols = 0
        phys_peer_cols = 0
        tol_margin = max(0.0, self.obstacle_margin - 1e-2)

        min_obs_clear = 50.0
        for j in uav_ids:
            p0 = np.asarray(start_positions[j], dtype=np.float32)
            pf = np.asarray(final_positions[j], dtype=np.float32)

            # Out-of-bounds physical violation check
            oob = (
                pf[0] < self.x_min - 1e-3 or pf[0] > self.x_max + 1e-3
                or pf[1] < self.y_min - 1e-3 or pf[1] > self.y_max + 1e-3
                or pf[2] < self.z_min - 1e-3 or pf[2] > self.z_max + 1e-3
            )
            if oob or segment_intersects_any_obstacle_3d(p0, pf, self.obs_table, margin=0.0):
                phys_obs_cols += 1
            if oob or segment_intersects_any_obstacle_3d(p0, pf, self.obs_table, margin=tol_margin):
                obs_margin_viols += 1

            c_seg = segment_min_obstacle_clearance_3d(p0, pf, self.obs_table, margin=0.0, default_if_empty=50.0)
            if c_seg < min_obs_clear:
                min_obs_clear = c_seg

        min_peer_sep = 100.0
        n_uavs = len(uav_ids)
        for idx_a in range(n_uavs):
            ja = uav_ids[idx_a]
            p0a, pfa = start_positions[ja], final_positions[ja]
            for idx_b in range(idx_a + 1, n_uavs):
                jb = uav_ids[idx_b]
                d_seg = segment_to_segment_min_distance_3d(p0a, pfa, start_positions[jb], final_positions[jb])
                if d_seg < min_peer_sep:
                    min_peer_sep = d_seg
                if d_seg < max(0.0, self.d_safe - 1e-2):
                    peer_margin_viols += 1
                if d_seg < max(0.0, self.physical_peer_diam - 1e-2):
                    phys_peer_cols += 1

        vel_viols = 0
        acc_viols = 0
        emerg_brake = 0
        max_exec_speed = 0.0
        max_exec_accel = 0.0
        if delta_t is not None and delta_t > 1e-6:
            dt = float(delta_t)
            for j in uav_ids:
                vx = (float(final_positions[j][0]) - float(start_positions[j][0])) / dt
                vy = (float(final_positions[j][1]) - float(start_positions[j][1])) / dt
                vz = (float(final_positions[j][2]) - float(start_positions[j][2])) / dt
                sp = math.sqrt(vx * vx + vy * vy + vz * vz)
                if sp > max_exec_speed:
                    max_exec_speed = sp
                if v_max is not None and sp > float(v_max) + 1e-3:
                    vel_viols += 1
                if prev_velocities is not None and j in prev_velocities:
                    pv = prev_velocities[j]
                    ax = (vx - float(pv[0])) / dt
                    ay = (vy - float(pv[1])) / dt
                    az = (vz - float(pv[2])) / dt
                    acc = math.sqrt(ax * ax + ay * ay + az * az)
                    if acc > max_exec_accel:
                        max_exec_accel = acc
                    if a_max is not None and acc > float(a_max) + 1e-3:
                        acc_viols += 1
                        if interventions > 0:
                            emerg_brake += 1

        prev_obs = max(0, int(proposed_obstacle_collisions) - obs_margin_viols)
        prev_peer = max(0, int(proposed_peer_collisions) - peer_margin_viols)
        actual_cols = obs_margin_viols + peer_margin_viols
        phys_cols = phys_obs_cols + phys_peer_cols

        return {
            "physical_obstacle_collisions": phys_obs_cols,
            "physical_peer_collisions": phys_peer_cols,
            "physical_collisions": phys_cols,
            "obstacle_margin_violations": obs_margin_viols,
            "peer_margin_violations": peer_margin_viols,
            "safety_margin_violations": actual_cols,
            "actual_obstacle_collisions": obs_margin_viols,
            "actual_peer_collisions": peer_margin_viols,
            "actual_collisions": actual_cols,
            "prevented_obstacle_collisions": prev_obs,
            "prevented_peer_collisions": prev_peer,
            "prevented_collisions": prev_obs + prev_peer,
            "min_obstacle_clearance": float(min_obs_clear),
            "min_inter_uav_separation": float(min_peer_sep),
            "velocity_limit_violations": vel_viols,
            "acceleration_limit_violations": acc_viols,
            "emergency_braking_events": emerg_brake,
            "max_executed_speed": float(max_exec_speed),
            "max_executed_accel": float(max_exec_accel),
            "kinematic_limits_verified": bool(vel_viols == 0 and acc_viols == 0),
            "safety_filter_verified": bool(actual_cols == 0 and phys_cols == 0),
        }

    def filter_trajectories(
        self,
        proposed_positions: Dict[int, np.ndarray],
        current_positions: Dict[int, np.ndarray],
        enable_filter: bool = True,
        prev_velocities: Optional[Dict[int, np.ndarray]] = None,
        v_max: Optional[float] = None,
        a_max: Optional[float] = None,
        delta_t: Optional[float] = None,
    ) -> Tuple[Dict[int, np.ndarray], int]:
        """Filters simultaneous UAV step displacements and runs independent final verification."""
        uav_ids = sorted(proposed_positions.keys())
        filtered: Dict[int, np.ndarray] = {
            j: np.asarray(proposed_positions[j], dtype=np.float32).copy() for j in uav_ids
        }
        interventions = 0
        proposed_obs_cols = 0
        proposed_peer_cols = 0

        if self.obs_table.count > 0:
            for j in uav_ids:
                p0 = np.asarray(current_positions[j], dtype=np.float32)
                p1 = filtered[j]
                if segment_intersects_any_obstacle_3d(p0, p1, self.obs_table, margin=self.obstacle_margin):
                    proposed_obs_cols += 1

        n_uavs = len(uav_ids)
        for idx_a in range(n_uavs):
            ja = uav_ids[idx_a]
            p0a, p1a = current_positions[ja], filtered[ja]
            for idx_b in range(idx_a + 1, n_uavs):
                jb = uav_ids[idx_b]
                collides, _ = self._relative_trajectory_collision(
                    p0a, p1a, current_positions[jb], filtered[jb], self.d_safe
                )
                if collides:
                    proposed_peer_cols += 1

        if enable_filter:
            if self.obs_table.count > 0:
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
                filtered[j][0] = min(max(filtered[j][0], self.x_min), self.x_max)
                filtered[j][1] = min(max(filtered[j][1], self.y_min), self.y_max)
                filtered[j][2] = min(max(filtered[j][2], self.z_min), self.z_max)

            for _ in range(3):
                any_peer_interv = False
                for idx_a in range(n_uavs):
                    ja = uav_ids[idx_a]
                    for idx_b in range(idx_a + 1, n_uavs):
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
            filtered[j][0] = min(max(filtered[j][0], self.x_min), self.x_max)
            filtered[j][1] = min(max(filtered[j][1], self.y_min), self.y_max)
            filtered[j][2] = min(max(filtered[j][2], self.z_min), self.z_max)

        final_check = self.verify_final_positions(
            filtered,
            current_positions,
            prev_velocities=prev_velocities,
            v_max=v_max,
            a_max=a_max,
            delta_t=delta_t,
            proposed_obstacle_collisions=proposed_obs_cols,
            proposed_peer_collisions=proposed_peer_cols,
            interventions=interventions,
        )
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
        prev_velocities: Optional[Dict[int, np.ndarray]] = None,
        v_max: Optional[float] = None,
        a_max: Optional[float] = None,
        delta_t: Optional[float] = None,
    ) -> Tuple[Dict[int, np.ndarray], int, Dict[str, Any]]:
        filtered, interventions = self.filter_trajectories(
            proposed_positions,
            current_positions,
            enable_filter=enable_filter,
            prev_velocities=prev_velocities,
            v_max=v_max,
            a_max=a_max,
            delta_t=delta_t,
        )
        return filtered, interventions, self.last_stats
