"""3D Optimal Reciprocal Collision Avoidance (ORCA) Cooperative Navigation Baseline.

Implements global 3D A* + Pure Pursuit preferred velocity generation paired with
canonical pairwise 3D Reciprocal Velocity Obstacle (ORCA) constraints (van den Berg et al.,
2011; RVO2-3D) solved via exact incremental spherical-region linear programming
(`linearProgram1_3d`, `linearProgram2_3d`, `linearProgram3_3d`, and minimum-penetration
infeasible fallback `linearProgram4_3d`), outputting normalized commands in [-1, 1]^3.

Also tracks exact post-solve half-plane satisfaction, sphere speed-bound satisfaction,
and LP infeasibility counts for full algorithmic transparency.
"""

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from env.geometry import (
    ObstacleTable,
    compile_obstacle_table,
    obstacle_outward_normal_3d,
)
from models.astar import AStarBaseline

_ORCA_EPS = 1e-5


def _solve_1d_along_line(
    planes: List[Tuple[np.ndarray, np.ndarray]],
    plane_no: int,
    line_point: np.ndarray,
    line_dir: np.ndarray,
    radius: float,
    opt_vel: np.ndarray,
    direction_opt: bool,
) -> Tuple[bool, np.ndarray]:
    """RVO2-3D linearProgram1: optimizes along 1D line constrained by sphere radius & planes 0..plane_no-1."""
    dot_p = float(np.dot(line_point, line_dir))
    disc = dot_p * dot_p + radius * radius - float(np.dot(line_point, line_point))
    if disc < 0.0:
        return False, np.zeros(3, dtype=np.float32)

    sqrt_d = math.sqrt(disc)
    t_left = -dot_p - sqrt_d
    t_right = -dot_p + sqrt_d

    for i in range(plane_no):
        pi, ni = planes[i]
        denom = float(np.dot(line_dir, ni))
        numer = float(np.dot(pi - line_point, ni))
        if abs(denom) <= _ORCA_EPS:
            if numer > 0.0:
                return False, np.zeros(3, dtype=np.float32)
            continue
        t = numer / denom
        if denom > 0.0:
            if t > t_left:
                t_left = t
        else:
            if t < t_right:
                t_right = t
        if t_left > t_right + _ORCA_EPS:
            return False, np.zeros(3, dtype=np.float32)

    if t_left > t_right:
        t_mid = 0.5 * (t_left + t_right)
        return True, (line_point + t_mid * line_dir).astype(np.float32)

    if direction_opt:
        t_opt = t_right if float(np.dot(opt_vel, line_dir)) > 0.0 else t_left
    else:
        t_opt = float(np.dot(line_dir, opt_vel - line_point))
        if t_opt < t_left:
            t_opt = t_left
        elif t_opt > t_right:
            t_opt = t_right
    return True, (line_point + t_opt * line_dir).astype(np.float32)


def _solve_2d_on_plane(
    planes: List[Tuple[np.ndarray, np.ndarray]],
    plane_no: int,
    radius: float,
    opt_vel: np.ndarray,
    direction_opt: bool,
) -> Tuple[bool, np.ndarray]:
    """RVO2-3D linearProgram2: optimizes on 2D disk formed by plane_no & sphere radius."""
    p_cur, n_cur = planes[plane_no]
    d_plane = float(np.dot(p_cur, n_cur))
    if abs(d_plane) > radius + _ORCA_EPS:
        return False, np.zeros(3, dtype=np.float32)

    plane_radius_sq = max(0.0, radius * radius - d_plane * d_plane)
    plane_center = d_plane * n_cur

    if direction_opt:
        opt_proj = opt_vel - float(np.dot(opt_vel, n_cur)) * n_cur
        opt_len_sq = float(np.dot(opt_proj, opt_proj))
        if opt_len_sq <= _ORCA_EPS:
            result = plane_center.copy()
        else:
            result = plane_center + math.sqrt(plane_radius_sq / opt_len_sq) * opt_proj
    else:
        opt_proj = opt_vel + float(np.dot(p_cur - opt_vel, n_cur)) * n_cur
        diff_c = opt_proj - plane_center
        len_sq = float(np.dot(diff_c, diff_c))
        if len_sq > plane_radius_sq and len_sq > 1e-12:
            result = plane_center + math.sqrt(plane_radius_sq / len_sq) * diff_c
        else:
            result = opt_proj

    for i in range(plane_no):
        pi, ni = planes[i]
        if float(np.dot(ni, pi - result)) > _ORCA_EPS:
            # Intersect plane i and plane_no along a 3D line
            cross_dir = np.cross(ni, n_cur)
            cross_sq = float(np.dot(cross_dir, cross_dir))
            if cross_sq <= _ORCA_EPS:
                # Nearly parallel planes: infeasible iff plane_no cannot satisfy plane i
                return False, result.astype(np.float32)
            line_dir = cross_dir / math.sqrt(cross_sq)
            # Vector perpendicular to both line_dir and n_cur lying inside plane_no pointing toward ni
            in_plane = np.cross(line_dir, n_cur)
            denom = float(np.dot(ni, in_plane))
            if abs(denom) <= _ORCA_EPS:
                return False, result.astype(np.float32)
            s = float(np.dot(pi - p_cur, ni)) / denom
            line_point = p_cur + s * in_plane
            ok, cand = _solve_1d_along_line(planes, i, line_point, line_dir, radius, opt_vel, direction_opt)
            if not ok:
                return False, result.astype(np.float32)
            result = cand
    return True, result.astype(np.float32)


def _solve_infeasible_3d(
    planes: List[Tuple[np.ndarray, np.ndarray]],
    num_obs_planes: int,
    begin_plane: int,
    radius: float,
    result: np.ndarray,
) -> np.ndarray:
    """RVO2-3D linearProgram4 / LP3 minimum-penetration fallback when constraints are mutually infeasible."""
    distance = 0.0
    cur = result.astype(np.float32).copy()
    for i in range(begin_plane, len(planes)):
        pi, ni = planes[i]
        viol = float(np.dot(ni, pi - cur))
        if viol > distance:
            # Build projected planes preserving static obstacle planes rigidly at index < num_obs_planes
            proj_planes: List[Tuple[np.ndarray, np.ndarray]] = []
            for j in range(num_obs_planes):
                proj_planes.append(planes[j])
            for j in range(num_obs_planes, i):
                pj, nj = planes[j]
                dot_nn = float(np.dot(ni, nj))
                if dot_nn >= 1.0 - _ORCA_EPS:
                    continue
                if dot_nn <= -1.0 + _ORCA_EPS:
                    pt_j = 0.5 * (pi + pj)
                else:
                    pt_j = pi + (float(np.dot(nj, pi - pj)) / (1.0 - dot_nn)) * ni
                n_diff = nj - ni
                nd_len = float(np.linalg.norm(n_diff))
                if nd_len > 1e-6:
                    proj_planes.append((pt_j.astype(np.float32), (n_diff / nd_len).astype(np.float32)))

            save_cur = cur.copy()
            temp_idx = len(proj_planes)
            proj_planes.append((pi, ni))
            # Optimize in direction of ni on projected constraints
            res_cand = cur.copy()
            failed = False
            for k in range(len(proj_planes)):
                pk, nk = proj_planes[k]
                if float(np.dot(nk, pk - res_cand)) > _ORCA_EPS:
                    ok, next_res = _solve_2d_on_plane(proj_planes, k, radius, ni, direction_opt=True)
                    if not ok:
                        failed = True
                        break
                    res_cand = next_res
            if not failed:
                cur = res_cand
            else:
                cur = save_cur
            distance = max(distance, float(np.dot(ni, pi - cur)))

    c_norm = float(np.linalg.norm(cur))
    if c_norm > radius and c_norm > 1e-8:
        cur = (cur * (radius / c_norm)).astype(np.float32)
    return cur.astype(np.float32)


def solve_orca_3d(
    planes: List[Tuple[np.ndarray, np.ndarray]],
    num_obs_planes: int,
    max_speed: float,
    v_pref: np.ndarray,
) -> Tuple[np.ndarray, bool, int, bool]:
    """Solves exact 3D ORCA constraints within ||v|| <= max_speed.

    Returns:
        (v_sol, used_lp3_infeasible_fallback, halfplane_violations, speed_violated)
    """
    v_opt = np.asarray(v_pref, dtype=np.float32).copy()
    v_norm = float(np.linalg.norm(v_opt))
    if v_norm > max_speed and v_norm > 1e-8:
        v_opt = (v_opt * (max_speed / v_norm)).astype(np.float32)

    cur = v_opt.copy()
    used_infeasible = False
    for i, (pi, ni) in enumerate(planes):
        if float(np.dot(ni, pi - cur)) > _ORCA_EPS:
            ok, cand = _solve_2d_on_plane(planes, i, max_speed, v_opt, direction_opt=False)
            if ok:
                cur = cand
            else:
                used_infeasible = True
                cur = _solve_infeasible_3d(planes, num_obs_planes, i, max_speed, cur)
                break

    hp_viols = 0
    for pi, ni in planes:
        if float(np.dot(ni, pi - cur)) > 1e-3:
            hp_viols += 1
    sp_viol = float(np.linalg.norm(cur)) > (max_speed + 1e-3)
    return cur.astype(np.float32), used_infeasible, hp_viols, sp_viol


class ORCANavigator:
    """3D Reciprocal Velocity Obstacle / ORCA local cooperative controller."""

    def __init__(
        self,
        obstacles: Sequence[Any],
        d_safe: float = 5.0,
        obstacle_margin: float = 2.0,
        sensing_radius: float = 25.0,
        v_max: float = 5.0,
        a_max: float = 2.0,
        delta_t: float = 0.5,
        time_horizon: float = 3.0,
        time_horizon_obs: float = 2.0,
    ):
        self.obs_table: ObstacleTable = compile_obstacle_table(obstacles)
        self.d_safe = float(d_safe)
        self.obstacle_margin = float(obstacle_margin)
        self.sensing_radius = float(sensing_radius)
        self.v_max = float(v_max)
        self.a_max = float(a_max)
        self.delta_t = float(delta_t)
        self.time_horizon = max(delta_t, float(time_horizon))
        self.time_horizon_obs = max(delta_t, float(time_horizon_obs))

        self.total_queries: int = 0
        self.lp3_infeasible_count: int = 0
        self.halfplane_violations: int = 0
        self.speed_violations: int = 0

    def update_obstacles(self, obstacles: Sequence[Any]) -> None:
        self.obs_table = compile_obstacle_table(obstacles)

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

        # 1. Static obstacle boundary half-planes within sensing radius
        for obs in self.obs_table.obstacles:
            d_surf, n_out = obstacle_outward_normal_3d(
                pos, obs, margin=self.obstacle_margin + 0.5
            )
            if d_surf > self.sensing_radius:
                continue
            min_normal_speed = -d_surf * inv_tau_obs if d_surf >= 0.0 else (-d_surf / self.delta_t)
            planes.append((n_out * float(min_normal_speed), n_out))

        num_obs_planes = len(planes)

        # 2. Pairwise 3D ORCA constraints against visible peer UAVs (RVO2-3D VO_tau geometry)
        comb_radius = self.d_safe + 0.5
        inv_tau = 1.0 / self.time_horizon
        pos_arr = np.asarray(pos, dtype=np.float32)
        vel_arr = np.asarray(vel, dtype=np.float32)

        for pid, p_other in peer_positions.items():
            if pid == uav_id:
                continue
            rel_pos = np.asarray(p_other, dtype=np.float32) - pos_arr
            dist_sq = float(np.dot(rel_pos, rel_pos))
            if dist_sq > self.sensing_radius * self.sensing_radius:
                continue

            v_other = np.asarray(peer_velocities.get(pid, np.zeros(3)), dtype=np.float32)
            rel_vel = vel_arr - v_other
            comb_r_sq = comb_radius * comb_radius

            if dist_sq > comb_r_sq:
                w = rel_vel - inv_tau * rel_pos
                w_len_sq = float(np.dot(w, w))
                dot_wp = float(np.dot(w, rel_pos))
                if dot_wp < 0.0 and (dot_wp * dot_wp) > comb_r_sq * w_len_sq:
                    w_len = math.sqrt(max(1e-10, w_len_sq))
                    unit_w = (w / w_len).astype(np.float32)
                    normal = unit_w
                    u = (comb_radius * inv_tau - w_len) * unit_w
                else:
                    dist = math.sqrt(dist_sq)
                    leg = math.sqrt(max(1e-10, dist_sq - comb_r_sq))
                    u_r = rel_pos / dist
                    q = np.cross(rel_pos, w)
                    q_sq = float(np.dot(q, q))
                    if q_sq > 1e-10:
                        w_perp = w - float(np.dot(w, u_r)) * u_r
                        perp_len = float(np.linalg.norm(w_perp))
                        u_perp = (w_perp / perp_len) if perp_len > 1e-8 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
                    else:
                        # Exact head-on/tail symmetry breaking perpendicular to rel_pos
                        if abs(float(u_r[2])) < 0.9:
                            cand = np.cross(u_r, np.array([0.0, 0.0, 1.0], dtype=np.float32))
                        else:
                            cand = np.cross(u_r, np.array([0.0, 1.0, 0.0], dtype=np.float32))
                        u_perp = cand / max(1e-8, float(np.linalg.norm(cand)))

                    sin_a = comb_radius / dist
                    cos_a = leg / dist
                    cone_dir = (cos_a * u_r + sin_a * u_perp).astype(np.float32)
                    normal = (-sin_a * u_r + cos_a * u_perp).astype(np.float32)
                    n_len = float(np.linalg.norm(normal))
                    if n_len > 1e-8:
                        normal = (normal / n_len).astype(np.float32)
                    u = (float(np.dot(rel_vel, cone_dir)) * cone_dir - rel_vel).astype(np.float32)
            else:
                # Non-tunneling outward escape half-plane when already inside combined separation ball
                dist = math.sqrt(max(1e-8, dist_sq))
                if dist_sq > 1e-6:
                    normal = (-rel_pos / dist).astype(np.float32)
                else:
                    normal = np.array([1.0 if uav_id < pid else -1.0, 0.0, 0.0], dtype=np.float32)
                inv_step = 1.0 / max(0.1, self.delta_t)
                sep_gap = max(0.0, comb_radius - dist)
                req_sep_speed = (sep_gap + 0.15) * inv_step
                cur_sep_speed = float(np.dot(rel_vel, normal))
                u = ((req_sep_speed - cur_sep_speed) * normal).astype(np.float32)

            other_stopped = bool(peer_arrived.get(pid, False)) if peer_arrived is not None else False
            share = 1.0 if other_stopped else 0.5
            point = (vel_arr + share * u).astype(np.float32)
            planes.append((point, normal))

        self.total_queries += 1
        v_pref_arr = np.asarray(v_pref, dtype=np.float32)
        if not planes:
            v_cmd = v_pref_arr
            if self.a_max > 0.0:
                max_dv = float(self.a_max * self.delta_t)
                dv = v_cmd - vel_arr
                dv_n = float(np.linalg.norm(dv))
                if dv_n > max_dv and dv_n > 1e-8:
                    v_cmd = (vel_arr + dv * (max_dv / dv_n)).astype(np.float32)
            vn = float(np.linalg.norm(v_cmd))
            if vn > self.v_max and vn > 1e-8:
                return (v_cmd * (self.v_max / vn)).astype(np.float32)
            return v_cmd

        # Prefer kinematically feasible (||dv|| <= a_max * dt) ORCA solution when it satisfies all half-planes & v_max
        if self.a_max > 0.0:
            max_dv = float(self.a_max * self.delta_t)
            dv_planes = [((pi - vel_arr).astype(np.float32), ni) for (pi, ni) in planes]
            dv_sol, used_lp3_a, hp_a, _ = solve_orca_3d(dv_planes, num_obs_planes, max_dv, (v_pref_arr - vel_arr).astype(np.float32))
            cand_a = (vel_arr + dv_sol).astype(np.float32)
            cand_n = float(np.linalg.norm(cand_a))
            if cand_n > self.v_max and cand_n > 1e-8:
                cand_a = (cand_a * (self.v_max / cand_n)).astype(np.float32)
            hp_cand = sum(1 for (pi, ni) in planes if float(np.dot(ni, pi - cand_a)) > 1e-3)
            if (not used_lp3_a) and hp_a == 0 and hp_cand == 0:
                return cand_a

        v_sol, used_lp3, hp_viols, sp_viol = solve_orca_3d(planes, num_obs_planes, self.v_max, v_pref_arr)
        if used_lp3:
            self.lp3_infeasible_count += 1
        self.halfplane_violations += hp_viols
        if sp_viol:
            self.speed_violations += 1
        return v_sol


class AStarORCABaseline(AStarBaseline):
    """Strong Classical Cooperative Navigation Baseline: 3D A* + Pure Pursuit + RVO2-3D ORCA."""

    def __init__(
        self,
        env: Optional[Any] = None,
        obstacles: Optional[list] = None,
        bounds: Tuple[float, float, float, float, float, float] = (0.0, 200.0, 0.0, 200.0, 0.0, 100.0),
        grid_res: float = 5.0,
        d_safe: float = 5.0,
        obstacle_margin: float = 2.0,
        defer_initial_plan: bool = False,
    ):
        self.orca: Optional[ORCANavigator] = None
        self.last_orca_time_ms: float = 0.0
        super().__init__(
            env=env,
            obstacles=obstacles,
            bounds=bounds,
            grid_res=grid_res,
            d_safe=d_safe,
            obstacle_margin=obstacle_margin,
            planner_type="astar",
            defer_initial_plan=defer_initial_plan,
        )

    def reset(self, seed: Optional[int] = None) -> None:
        super().reset(seed=seed)
        if self.env is not None:
            p_cfg = self.env.cfg.physics
            obs_list = list(getattr(self.env, "active_obstacles", self.env.cfg.airspace.obstacles))
            self.orca = ORCANavigator(
                obstacles=obs_list,
                d_safe=p_cfg.d_safe,
                obstacle_margin=p_cfg.obstacle_margin,
                sensing_radius=self.env.cfg.perception.sensing_radius,
                v_max=p_cfg.v_max,
                a_max=p_cfg.a_max,
                delta_t=p_cfg.delta_t,
            )

    def select_actions(self, obs_dict: Dict[int, np.ndarray]) -> Dict[int, np.ndarray]:
        pref_actions = super().select_actions(obs_dict)
        if self.orca is None:
            self.reset()
        p_cfg = self.env.cfg.physics
        v_max = max(1e-6, float(p_cfg.v_max))

        t_orca0 = time.perf_counter()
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
        self.last_orca_time_ms = (time.perf_counter() - t_orca0) * 1000.0
        return out
