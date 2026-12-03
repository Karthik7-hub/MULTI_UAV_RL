"""Analytical Continuous 3D Kinematic Projection Safety Filter.

Provides synchronized continuous swept safety filtering and independent post-filter
final collision and kinematic constraint verification against:
1. Finite-height cylindrical & spherical 3D obstacles (via `env.geometry`)
2. Continuous relative inter-UAV trajectory separation (`d_safe`)
3. Airspace geofence bounds containment
4. Physical vs safety-margin collision classification & post-filter v_max / a_max checks
"""

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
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
    obstacles: Union[Sequence[Any], ObstacleTable],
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
        obstacles: Union[Sequence[Any], ObstacleTable],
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
            "per_uav_interventions": {},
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
            "collided_uav_ids": {},
            "per_uav_obstacle_collisions": {},
            "per_uav_peer_collisions": {},
            "min_obstacle_clearance": 50.0,
            "min_inter_uav_separation": None,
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
        collided_uav_ids: Dict[int, bool] = {j: False for j in uav_ids}
        per_uav_obs_cols: Dict[int, int] = {j: 0 for j in uav_ids}
        per_uav_peer_cols: Dict[int, int] = {j: 0 for j in uav_ids}

        min_obs_clear = float("inf") if self.obs_table.count > 0 else 50.0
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
                per_uav_obs_cols[j] += 1
                collided_uav_ids[j] = True

            c_seg = segment_min_obstacle_clearance_3d(p0, pf, self.obs_table, margin=0.0, default_if_empty=50.0)
            if c_seg < min_obs_clear:
                min_obs_clear = c_seg
        if min_obs_clear == float("inf"):
            min_obs_clear = 50.0

        n_uavs = len(uav_ids)
        min_peer_sep = float("inf") if n_uavs >= 2 else None
        for idx_a in range(n_uavs):
            ja = uav_ids[idx_a]
            p0a, pfa = start_positions[ja], final_positions[ja]
            for idx_b in range(idx_a + 1, n_uavs):
                jb = uav_ids[idx_b]
                d_seg = segment_to_segment_min_distance_3d(p0a, pfa, start_positions[jb], final_positions[jb])
                if min_peer_sep is None or d_seg < min_peer_sep:
                    min_peer_sep = d_seg
                if d_seg < max(0.0, self.d_safe - 1e-2):
                    peer_margin_viols += 1
                    per_uav_peer_cols[ja] += 1
                    per_uav_peer_cols[jb] += 1
                    collided_uav_ids[ja] = True
                    collided_uav_ids[jb] = True
                if d_seg < max(0.0, self.physical_peer_diam - 1e-2):
                    phys_peer_cols += 1
        if min_peer_sep is None or not math.isfinite(min_peer_sep):
            min_peer_sep = None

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
            "collided_uav_ids": collided_uav_ids,
            "per_uav_obstacle_collisions": per_uav_obs_cols,
            "per_uav_peer_collisions": per_uav_peer_cols,
            "prevented_obstacle_collisions": prev_obs,
            "prevented_peer_collisions": prev_peer,
            "prevented_collisions": prev_obs + prev_peer,
            "min_obstacle_clearance": float(min_obs_clear),
            "min_inter_uav_separation": float(min_peer_sep) if min_peer_sep is not None else None,
            "velocity_limit_violations": vel_viols,
            "acceleration_limit_violations": acc_viols,
            "emergency_braking_events": emerg_brake,
            "max_executed_speed": float(max_exec_speed),
            "max_executed_accel": float(max_exec_accel),
            "kinematic_limits_verified": bool(vel_viols == 0 and acc_viols == 0),
            "safety_filter_verified": bool(actual_cols == 0 and phys_cols == 0),
        }

    @staticmethod
    def _project_velocity_kinematic(
        v_target: np.ndarray,
        v_prev: Optional[np.ndarray],
        v_max: Optional[float],
        a_max: Optional[float],
        delta_t: float,
    ) -> np.ndarray:
        """Projects v_target onto convex intersection {||v|| <= v_max} cap {||v - v_prev|| <= a_max * dt}."""
        v = np.asarray(v_target, dtype=np.float32).copy()
        max_dv = (float(a_max) * delta_t) if (a_max is not None and v_prev is not None) else None
        for _ in range(4):
            if max_dv is not None and v_prev is not None:
                dv = v - v_prev
                dv_norm = float(np.linalg.norm(dv))
                if dv_norm > max_dv and dv_norm > 1e-8:
                    v = v_prev + dv * (max_dv / dv_norm)
            if v_max is not None:
                sp = float(np.linalg.norm(v))
                if sp > float(v_max) and sp > 1e-8:
                    v = v * (float(v_max) / sp)
        return v.astype(np.float32)

    def _segment_safe_for_uav(
        self,
        j: int,
        p0: np.ndarray,
        p1: np.ndarray,
        uav_ids: List[int],
        current_positions: Dict[int, np.ndarray],
        filtered_positions: Dict[int, np.ndarray],
    ) -> bool:
        if (
            p1[0] < self.x_min or p1[0] > self.x_max
            or p1[1] < self.y_min or p1[1] > self.y_max
            or p1[2] < self.z_min or p1[2] > self.z_max
        ):
            return False
        tol_margin = max(0.0, self.obstacle_margin - 1e-2)
        if self.obs_table.count > 0 and segment_intersects_any_obstacle_3d(p0, p1, self.obs_table, margin=tol_margin):
            return False
        for k in uav_ids:
            if k == j:
                continue
            collides, _ = self._relative_trajectory_collision(
                p0, p1, current_positions[k], filtered_positions[k], max(0.0, self.d_safe - 1e-2)
            )
            if collides:
                return False
        return True

    @staticmethod
    def _pure_brake_rollout(
        p_start: np.ndarray,
        v_start: np.ndarray,
        max_dv: float,
        dt: float,
        n_tail: int,
    ) -> Tuple[List[np.ndarray], int]:
        """Rolls out a pure longitudinal deceleration sequence within max_dv per step.

        Returns `(points, moving_steps)` where `points` has length `n_tail + 1`
        starting at `p_start` and `moving_steps` counts non-stationary steps.
        """
        pts: List[np.ndarray] = [np.asarray(p_start, dtype=np.float32)]
        p = np.asarray(p_start, dtype=np.float32).copy()
        v = np.asarray(v_start, dtype=np.float32).copy()
        moving_steps = 0
        for step_idx in range(n_tail):
            sp = float(np.linalg.norm(v))
            if sp > 1e-6:
                if sp <= max_dv + 1e-6:
                    v = np.zeros(3, dtype=np.float32)
                else:
                    v = v * ((sp - max_dv) / sp)
                    p = (p + v * dt).astype(np.float32)
                if float(np.linalg.norm(v)) > 1e-6:
                    moving_steps = step_idx + 1
            pts.append(p.copy())
        return pts, moving_steps

    def _is_kinematic_tail_safe(
        self,
        j: int,
        p0: np.ndarray,
        v_cand: np.ndarray,
        peer_tails: Dict[int, Tuple[List[np.ndarray], int]],
        max_dv: float,
        dt: float,
        n_tail: int,
        peer_buf: float,
    ) -> bool:
        """Checks 1-step plus pure-deceleration braking tail against bounds, obstacles, and peers."""
        p1 = (p0 + v_cand * dt).astype(np.float32)
        if (
            p1[0] < self.x_min or p1[0] > self.x_max
            or p1[1] < self.y_min or p1[1] > self.y_max
            or p1[2] < self.z_min or p1[2] > self.z_max
        ):
            return False

        rollout_pts, moving_roll = self._pure_brake_rollout(p1, v_cand, max_dv, dt, n_tail)
        tail = [np.asarray(p0, dtype=np.float32)] + rollout_pts
        moving_steps = moving_roll + 1 if float(np.linalg.norm(v_cand)) > 1e-6 else moving_roll

        tol_margin = max(0.0, self.obstacle_margin - 1e-2)
        for idx in range(moving_steps):
            qa, qb = tail[idx], tail[idx + 1]
            if (
                qb[0] < self.x_min or qb[0] > self.x_max
                or qb[1] < self.y_min or qb[1] > self.y_max
                or qb[2] < self.z_min or qb[2] > self.z_max
            ):
                return False
            if self.obs_table.count > 0 and segment_intersects_any_obstacle_3d(qa, qb, self.obs_table, margin=tol_margin):
                return False

        if self.obs_table.count > 0 and moving_steps == 0:
            if segment_intersects_any_obstacle_3d(tail[0], tail[1], self.obs_table, margin=tol_margin):
                return False

        req_sep_1 = max(0.0, self.d_safe - 1e-2)
        cull_r = (
            float(np.linalg.norm(v_cand) * dt)
            + float(len(tail) * max_dv * dt * 2.5)
            + req_sep_1
            + 12.0
        )
        for k, (k_tail, k_moving) in peer_tails.items():
            if k == j:
                continue
            if float(np.linalg.norm(p0 - k_tail[0])) > cull_r:
                continue
            check_steps = max(1, min(len(tail) - 1, max(moving_steps, k_moving)))
            for idx in range(check_steps):
                req_d = req_sep_1 if idx == 0 else max(req_sep_1, self.d_safe + peer_buf)
                d_seg = segment_to_segment_min_distance_3d(tail[idx], tail[idx + 1], k_tail[idx], k_tail[idx + 1])
                if d_seg < req_d:
                    return False
        return True

    def _apply_predictive_kinematic_braking(
        self,
        uav_ids: List[int],
        filtered: Dict[int, np.ndarray],
        current_positions: Dict[int, np.ndarray],
        prev_velocities: Dict[int, np.ndarray],
        v_max: Optional[float],
        a_max: float,
        dt: float,
        uav_intervened: Dict[int, bool],
    ) -> int:
        """Anticipates obstacle/geofence/peer stopping bounds via kinematic deceleration.

        Preserves honest planner stalling without adding artificial peer coordination,
        and leaves only physically inescapable traps to the reactive geometric backstop.
        """
        max_dv = float(a_max) * dt
        prop_kin: Dict[int, np.ndarray] = {}
        min_brake: Dict[int, np.ndarray] = {}
        prop_kin_pos: Dict[int, np.ndarray] = {}
        max_speed = float(v_max) if v_max is not None else 0.0

        for j in uav_ids:
            p0 = np.asarray(current_positions[j], dtype=np.float32)
            vt = ((filtered[j] - p0) / dt).astype(np.float32)
            pv = prev_velocities.get(j)
            if pv is not None:
                max_speed = max(max_speed, float(np.linalg.norm(pv)))
            vk = self._project_velocity_kinematic(vt, pv, v_max, a_max, dt)
            prop_kin[j] = vk
            max_speed = max(max_speed, float(np.linalg.norm(vk)))
            prop_kin_pos[j] = (p0 + vk * dt).astype(np.float32)
            min_brake[j] = self._project_velocity_kinematic(
                np.zeros(3, dtype=np.float32), pv, v_max, a_max, dt
            )

        n_tail = max(1, int(math.ceil(max(1.0, max_speed) / max(1e-4, max_dv)))) + 1
        peer_buf = 0.5 * float(a_max) * dt * dt

        all_tails: Dict[int, Tuple[List[np.ndarray], int]] = {}
        for k in uav_ids:
            p0k = np.asarray(current_positions[k], dtype=np.float32)
            p1k = (p0k + prop_kin[k] * dt).astype(np.float32)
            pts_k, mov_k = self._pure_brake_rollout(p1k, prop_kin[k], max_dv, dt, n_tail)
            all_tails[k] = ([p0k] + pts_k, mov_k + (1 if float(np.linalg.norm(prop_kin[k])) > 1e-6 else 0))

        chosen_v: Dict[int, np.ndarray] = dict(prop_kin)
        conflict_set = set()
        for j in uav_ids:
            p0 = np.asarray(current_positions[j], dtype=np.float32)
            if not self._is_kinematic_tail_safe(j, p0, prop_kin[j], all_tails, max_dv, dt, n_tail, peer_buf):
                conflict_set.add(j)

        if conflict_set:
            for j in conflict_set:
                chosen_v[j] = min_brake[j]

            for _ in range(2):
                peer_tails: Dict[int, Tuple[List[np.ndarray], int]] = {}
                for k in uav_ids:
                    p0k = np.asarray(current_positions[k], dtype=np.float32)
                    p1k = (p0k + chosen_v[k] * dt).astype(np.float32)
                    pts_k, mov_k = self._pure_brake_rollout(p1k, chosen_v[k], max_dv, dt, n_tail)
                    peer_tails[k] = ([p0k] + pts_k, mov_k + (1 if float(np.linalg.norm(chosen_v[k])) > 1e-6 else 0))

                any_changed = False
                for j in uav_ids:
                    p0 = np.asarray(current_positions[j], dtype=np.float32)
                    pv = prev_velocities.get(j)
                    vt = prop_kin[j]
                    best_v: Optional[np.ndarray] = None

                    for beta in (1.0, 0.8, 0.6, 0.4, 0.2, 0.0):
                        v_try = self._project_velocity_kinematic(vt * beta, pv, v_max, a_max, dt)
                        if self._is_kinematic_tail_safe(j, p0, v_try, peer_tails, max_dv, dt, n_tail, peer_buf):
                            best_v = v_try
                            break

                    if best_v is None and pv is not None:
                        for beta in (0.5, 0.0):
                            v_try = self._project_velocity_kinematic(pv * beta, pv, v_max, a_max, dt)
                            if self._is_kinematic_tail_safe(j, p0, v_try, peer_tails, max_dv, dt, n_tail, peer_buf):
                                best_v = v_try
                                break

                    if best_v is None and pv is not None:
                        pv_xy = math.hypot(float(pv[0]), float(pv[1]))
                        px_u, py_u = (
                            (-float(pv[1]) / pv_xy, float(pv[0]) / pv_xy) if pv_xy > 1e-4 else (0.0, 1.0)
                        )
                        relief_dirs = (
                            np.array([px_u, py_u, 0.0], dtype=np.float32),
                            np.array([-px_u, -py_u, 0.0], dtype=np.float32),
                            np.array([0.0, 0.0, 1.0], dtype=np.float32),
                            np.array([0.0, 0.0, -1.0], dtype=np.float32),
                        )
                        for base_v in (min_brake[j], np.zeros(3, dtype=np.float32)):
                            for dv_dir in relief_dirs:
                                v_try = self._project_velocity_kinematic(base_v + dv_dir * max_dv, pv, v_max, a_max, dt)
                                if self._is_kinematic_tail_safe(j, p0, v_try, peer_tails, max_dv, dt, n_tail, peer_buf):
                                    best_v = v_try
                                    break
                            if best_v is not None:
                                break

                    # Never relax into an unbraked 1-step move that lacks a safe stopping tail;
                    # default directly to kinematically bounded maximum braking.
                    if best_v is None:
                        best_v = min_brake[j]

                    if not np.allclose(chosen_v[j], best_v, atol=1e-5):
                        any_changed = True
                    chosen_v[j] = best_v
                    p1j = (p0 + best_v * dt).astype(np.float32)
                    pts_j, mov_j = self._pure_brake_rollout(p1j, best_v, max_dv, dt, n_tail)
                    peer_tails[j] = ([p0] + pts_j, mov_j + (1 if float(np.linalg.norm(best_v)) > 1e-6 else 0))

                if not any_changed:
                    break

        pred_interventions = 0
        for j in uav_ids:
            p0 = np.asarray(current_positions[j], dtype=np.float32)
            filtered[j] = (p0 + chosen_v[j] * dt).astype(np.float32)
            if conflict_set and float(np.linalg.norm(filtered[j] - prop_kin_pos[j])) > 1e-3:
                pred_interventions += 1
                uav_intervened[j] = True
        return pred_interventions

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
        uav_intervened: Dict[int, bool] = {j: False for j in uav_ids}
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
            if delta_t is not None and delta_t > 1e-6 and a_max is not None and prev_velocities is not None:
                interventions += self._apply_predictive_kinematic_braking(
                    uav_ids=uav_ids,
                    filtered=filtered,
                    current_positions=current_positions,
                    prev_velocities=prev_velocities,
                    v_max=v_max,
                    a_max=float(a_max),
                    dt=float(delta_t),
                    uav_intervened=uav_intervened,
                )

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
                                uav_intervened[j] = True
                                any_obs_interv = True
                                p_safe = self._project_from_obstacle(p0, p1, obs, t_entry)
                                filtered[j] = p_safe
                                p1 = p_safe
                    if not any_obs_interv:
                        break

            for j in uav_ids:
                cx = min(max(filtered[j][0], self.x_min), self.x_max)
                cy = min(max(filtered[j][1], self.y_min), self.y_max)
                cz = min(max(filtered[j][2], self.z_min), self.z_max)
                if abs(cx - filtered[j][0]) > 1e-4 or abs(cy - filtered[j][1]) > 1e-4 or abs(cz - filtered[j][2]) > 1e-4:
                    interventions += 1
                    uav_intervened[j] = True
                filtered[j][0], filtered[j][1], filtered[j][2] = cx, cy, cz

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
                        uav_intervened[ja] = True
                        uav_intervened[jb] = True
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
                cx = min(max(filtered[j][0], self.x_min), self.x_max)
                cy = min(max(filtered[j][1], self.y_min), self.y_max)
                cz = min(max(filtered[j][2], self.z_min), self.z_max)
                if abs(cx - filtered[j][0]) > 1e-4 or abs(cy - filtered[j][1]) > 1e-4 or abs(cz - filtered[j][2]) > 1e-4:
                    uav_intervened[j] = True
                filtered[j][0], filtered[j][1], filtered[j][2] = cx, cy, cz

            # Post-projection kinematic regularization: keep all executed displacements
            # within (v_max, a_max) whenever a kinematically feasible safe trajectory exists.
            if delta_t is not None and delta_t > 1e-6 and (v_max is not None or a_max is not None):
                dt = float(delta_t)
                for j in uav_ids:
                    p0 = np.asarray(current_positions[j], dtype=np.float32)
                    p1 = filtered[j]
                    v_tgt = ((p1 - p0) / dt).astype(np.float32)
                    sp = float(np.linalg.norm(v_tgt))
                    pv = None if prev_velocities is None else prev_velocities.get(j)
                    acc = float(np.linalg.norm((v_tgt - pv) / dt)) if pv is not None else 0.0
                    needs_v = (v_max is not None and sp > float(v_max) + 1e-4)
                    needs_a = (a_max is not None and pv is not None and acc > float(a_max) + 1e-4)
                    if not (needs_v or needs_a):
                        continue

                    v_kin = self._project_velocity_kinematic(v_tgt, pv, v_max, a_max, dt)
                    p_kin = (p0 + v_kin * dt).astype(np.float32)
                    if self._segment_safe_for_uav(j, p0, p_kin, uav_ids, current_positions, filtered):
                        filtered[j] = p_kin
                    elif pv is not None:
                        v_prop = ((np.asarray(proposed_positions[j], dtype=np.float32) - p0) / dt).astype(np.float32)
                        max_dv = (float(a_max) * dt) if a_max is not None else float(v_max or 5.0)
                        pv_xy = math.hypot(float(pv[0]), float(pv[1]))
                        if pv_xy > 1e-4:
                            px_u, py_u = -float(pv[1]) / pv_xy, float(pv[0]) / pv_xy
                        else:
                            px_u, py_u = 0.0, 1.0
                        cand_targets = [
                            v_prop,
                            pv + np.array([px_u * max_dv, py_u * max_dv, 0.0], dtype=np.float32),
                            pv + np.array([-px_u * max_dv, -py_u * max_dv, 0.0], dtype=np.float32),
                            pv + np.array([0.0, 0.0, max_dv], dtype=np.float32),
                            pv + np.array([0.0, 0.0, -max_dv], dtype=np.float32),
                            np.zeros(3, dtype=np.float32),
                        ]
                        for c_tgt in cand_targets:
                            vc_kin = self._project_velocity_kinematic(c_tgt, pv, v_max, a_max, dt)
                            pc_kin = (p0 + vc_kin * dt).astype(np.float32)
                            if self._segment_safe_for_uav(j, p0, pc_kin, uav_ids, current_positions, filtered):
                                filtered[j] = pc_kin
                                break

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
            "per_uav_interventions": uav_intervened,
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
