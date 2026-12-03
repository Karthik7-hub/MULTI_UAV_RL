"""Deterministic 3D A* Path Planner, Pure Pursuit Tracker, and Navigation Baselines.

Supports finite-height cylinders and 3D spheres via `env.geometry`, continuous
3D collision checking, Pure Pursuit waypoint tracking, safe replanning, and
navigation-only flat A*, HPA*, and hybrid MAPPO residual controllers.
"""

from collections import OrderedDict
import heapq
import math
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from env.geometry import (
    compute_min_obstacle_clearance_3d,
    is_point_valid_3d,
    normalize_obstacles,
    obstacle_outward_normal_3d,
    segment_intersects_any_obstacle_3d,
)
from env.observation_builder import PrecomputedPolyline, compute_path_deviation_and_remaining
from env.safety_filter import SafetyFilter, compute_min_clearance

class GeometricDetourPlanner:
    """
    Analytical Geometric Waypoint Detour Heuristic.
    Computes a lateral perpendicular bypass waypoint around intersecting 3D cylinders or spheres.
    """
    def __init__(self, obstacles: List[Any], d_safe: float = 5.0, obstacle_margin: float = 2.0):
        self.obstacles = list(obstacles)
        self.norm_obstacles = normalize_obstacles(self.obstacles)
        self.d_safe = float(d_safe)
        self.eff_margin = (self.d_safe / 2.0) + float(obstacle_margin)
        self.last_planning_time_ms: float = 0.0

    def plan_path_with_time(self, start: np.ndarray, goal: np.ndarray) -> Tuple[List[np.ndarray], float]:
        t0 = time.perf_counter()
        start_arr = np.asarray(start, dtype=np.float32)
        goal_arr = np.asarray(goal, dtype=np.float32)
        blocked_obs = None
        for obs in self.norm_obstacles:
            if segment_intersects_any_obstacle_3d(start_arr, goal_arr, (obs,), margin=self.eff_margin):
                blocked_obs = obs
                break

        if blocked_obs is None:
            dt = (time.perf_counter() - t0) * 1000.0
            self.last_planning_time_ms = dt
            return [start_arr, goal_arr], dt

        center_pt = np.array([blocked_obs.cx, blocked_obs.cy, start_arr[2]], dtype=np.float32)
        dir_vec = goal_arr[:2] - start_arr[:2]
        d_len = float(np.linalg.norm(dir_vec))
        if d_len > 1e-4:
            u_dir = dir_vec / d_len
            n_perp = np.array([-u_dir[1], u_dir[0]], dtype=np.float32)
        else:
            n_perp = np.array([0.0, 1.0], dtype=np.float32)

        detour_dist = float(blocked_obs.radius) + self.eff_margin + 2.0
        _, n_away = obstacle_outward_normal_3d(center_pt + np.array([n_perp[0], n_perp[1], 0.0], dtype=np.float32) * detour_dist, blocked_obs, margin=0.0)
        detour_xy = np.array([blocked_obs.cx, blocked_obs.cy], dtype=np.float32) + n_perp * detour_dist
        detour_z = float(blocked_obs.cz if blocked_obs.kind == "sphere" else start_arr[2])
        if blocked_obs.kind == "sphere" and np.linalg.norm(n_away) > 1e-4:
            detour_pt = np.array([blocked_obs.cx, blocked_obs.cy, blocked_obs.cz], dtype=np.float32) + np.array([n_perp[0], n_perp[1], 0.0], dtype=np.float32) * detour_dist
        else:
            detour_pt = np.array([detour_xy[0], detour_xy[1], detour_z], dtype=np.float32)
        dt = (time.perf_counter() - t0) * 1000.0
        self.last_planning_time_ms = dt
        return [start_arr, detour_pt, goal_arr], dt

    def plan_path(self, start: np.ndarray, goal: np.ndarray) -> List[np.ndarray]:
        path, _ = self.plan_path_with_time(start, goal)
        return path

class AStar3DPlanner:
    """
    Genuine 3D Grid Graph Search A* Path Planner.
    - Operates on a 3D discretized grid with 26-connected spatial neighbor transitions.
    - Evaluates priority f(n) = g(n) + h(n), where h(n) = Euclidean distance to goal.
    - Collision checks against 3D cylindrical and spherical obstacles (finite height, radius + eff_margin).
    - Employs continuous segment validation, line-of-sight shortcutting, and fair static voxel caching.
    """

    _STATIC_GRID_CACHE: "OrderedDict[Tuple[Any, ...], Tuple[np.ndarray, int]]" = OrderedDict()
    _MAX_GRID_CACHE: int = 128

    def __init__(
        self,
        obstacles: List[Any],
        bounds: Tuple[float, float, float, float, float, float] = (0.0, 200.0, 0.0, 200.0, 0.0, 100.0),
        grid_res: float = 5.0,
        d_safe: float = 5.0,
        obstacle_margin: float = 2.0,
        use_grid_cache: bool = True,
    ):
        self.obstacles = list(obstacles)
        self._norm_obstacles = normalize_obstacles(self.obstacles)
        self.bounds = tuple(float(v) for v in bounds)
        self.grid_res = float(grid_res)
        self.d_safe = float(d_safe)
        self.obstacle_margin = float(obstacle_margin)
        self.eff_margin = (self.d_safe / 2.0) + self.obstacle_margin
        self.use_grid_cache = bool(use_grid_cache)
        self.last_planning_time_ms: float = 0.0
        self.last_query_time_ms: float = 0.0
        self.cold_start_prep_ms: float = 0.0
        self.static_grid_hit: bool = False
        self.graph_memory_bytes: int = 0
        self.last_expansions: int = 0
        self.last_explored: List[Tuple[float, float, float]] = []
        self._valid_grid: Optional[np.ndarray] = None

        if self.use_grid_cache and max(self.bounds[1] - self.bounds[0], self.bounds[3] - self.bounds[2]) >= 80.0:
            self._init_static_voxel_cache()

    def _init_static_voxel_cache(self) -> None:
        t0 = time.perf_counter()
        key = (self.bounds, round(self.grid_res, 6), round(self.eff_margin, 6), self._norm_obstacles)
        cached = self._STATIC_GRID_CACHE.get(key)
        if cached is not None:
            self._STATIC_GRID_CACHE.move_to_end(key)
            self._valid_grid, self.graph_memory_bytes = cached
            self.static_grid_hit = True
            self.cold_start_prep_ms = (time.perf_counter() - t0) * 1000.0
            return

        x0, x1, y0, y1, z0, z1 = self.bounds
        res = self.grid_res
        nx = max(1, int(math.floor((x1 - x0 + 1e-6) / res)) + 1)
        ny = max(1, int(math.floor((y1 - y0 + 1e-6) / res)) + 1)
        nz = max(1, int(math.floor((z1 - z0 + 1e-6) / res)) + 1)
        valid = np.ones((nx, ny, nz), dtype=bool)
        if self._norm_obstacles:
            xs = (x0 + np.arange(nx, dtype=np.float32) * res)[:, None, None]
            ys = (y0 + np.arange(ny, dtype=np.float32) * res)[None, :, None]
            zs = (z0 + np.arange(nz, dtype=np.float32) * res)[None, None, :]
            for obs in self._norm_obstacles:
                er = obs.radius + self.eff_margin
                if obs.kind == "sphere":
                    valid &= ((xs - obs.cx) ** 2 + (ys - obs.cy) ** 2 + (zs - obs.cz) ** 2) >= (er * er)
                else:
                    zm = (zs >= obs.z_min - self.eff_margin) & (zs <= obs.z_max + self.eff_margin)
                    xym = ((xs - obs.cx) ** 2 + (ys - obs.cy) ** 2) < (er * er)
                    valid &= ~(xym & zm)
        nbytes = int(valid.nbytes)
        self._STATIC_GRID_CACHE[key] = (valid, nbytes)
        if len(self._STATIC_GRID_CACHE) > self._MAX_GRID_CACHE:
            self._STATIC_GRID_CACHE.popitem(last=False)
        self._valid_grid = valid
        self.graph_memory_bytes = nbytes
        self.static_grid_hit = False
        self.cold_start_prep_ms = (time.perf_counter() - t0) * 1000.0

    @classmethod
    def clear_grid_cache(cls) -> None:
        cls._STATIC_GRID_CACHE.clear()

    def is_point_valid(self, p: Any) -> bool:
        """Checks airspace bounds and finite-height cylinder/sphere obstacle containment."""
        return is_point_valid_3d(p, self._norm_obstacles, bounds=self.bounds, margin=self.eff_margin)

    def check_segment_obstacle_intersection(self, p1: Any, p2: Any) -> bool:
        """Exact continuous 3D line-segment intersection testing against finite-height cylinders and spheres."""
        dx = float(p2[0]) - float(p1[0])
        dy = float(p2[1]) - float(p1[1])
        dz = float(p2[2]) - float(p1[2])
        if (dx * dx + dy * dy + dz * dz) < 1e-8:
            return not self.is_point_valid(p1)
        return segment_intersects_any_obstacle_3d(p1, p2, self._norm_obstacles, margin=self.eff_margin)

    def is_segment_valid(self, p1: Any, p2: Any) -> bool:
        """Continuous collision checking along line segment with zero tunneling."""
        if not self.is_point_valid(p1) or not self.is_point_valid(p2):
            return False
        return not self.check_segment_obstacle_intersection(p1, p2)

    def _snap_valid_node(
        self,
        pt: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
        search_bounds: Tuple[float, float, float, float, float, float],
    ) -> Optional[Tuple[float, float, float]]:
        """Snaps pt to nearest grid coordinate within search_bounds that connects validly to pt."""
        res = self.grid_res
        idx = np.round((pt - lo) / res)
        snapped = np.clip(lo + idx * res, lo, hi)
        node = (float(snapped[0]), float(snapped[1]), float(snapped[2]))
        if is_point_valid_3d(np.asarray(node, dtype=np.float32), self.obstacles, bounds=search_bounds, margin=self.eff_margin):
            if self.is_segment_valid(pt, np.asarray(node, dtype=np.float32)):
                return node

        candidates = []
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                for c in (-1, 0, 1):
                    cand = np.clip(snapped + res * np.array([a, b, c], dtype=np.float32), lo, hi)
                    c_tuple = (float(cand[0]), float(cand[1]), float(cand[2]))
                    if is_point_valid_3d(cand, self.obstacles, bounds=search_bounds, margin=self.eff_margin):
                        if self.is_segment_valid(pt, cand):
                            candidates.append((float(np.linalg.norm(cand - pt)), c_tuple))
        if not candidates:
            return None
        candidates.sort(key=lambda x: x[0])
        return candidates[0][1]

    def plan_path_with_details(
        self,
        start: np.ndarray,
        goal: np.ndarray,
        max_expansions: int = 50000,
    ) -> Tuple[Optional[List[np.ndarray]], float, List[Tuple[float, float, float]]]:
        """
        Executes genuine 3D A* graph search from start to goal.
        Returns:
            waypoints: List of 3D coordinates (with line-of-sight smoothing), or None if blocked
            planning_time_ms: Wall-clock execution time in milliseconds
            explored_nodes: Discretized 3D points expanded during graph search
        """
        t0 = time.perf_counter()
        start = np.array(start, dtype=np.float32)
        goal = np.array(goal, dtype=np.float32)
        self.last_expansions = 0
        self.last_explored = []

        if not self.is_point_valid(start) or not self.is_point_valid(goal):
            dt = (time.perf_counter() - t0) * 1000.0
            self.last_planning_time_ms = dt
            self.last_query_time_ms = dt
            return None, dt, []

        # Fast line-of-sight check: ONLY returns straight line if analytical check proves 100% collision-free
        if self.is_segment_valid(start, goal):
            dt = (time.perf_counter() - t0) * 1000.0
            self.last_planning_time_ms = dt
            self.last_query_time_ms = dt
            return [start, goal], dt, []

        lo = np.array([self.bounds[0], self.bounds[2], self.bounds[4]], dtype=np.float32)
        hi = np.array([self.bounds[1], self.bounds[3], self.bounds[5]], dtype=np.float32)

        s_node = self._snap_valid_node(start, lo, hi, self.bounds)
        if s_node is None:
            dt = (time.perf_counter() - t0) * 1000.0
            self.last_planning_time_ms = dt
            self.last_query_time_ms = dt
            return None, dt, []

        g_node = self._snap_valid_node(goal, lo, hi, self.bounds)
        if g_node is None:
            # Allow direct connection from last expanded node if snapped goal isn't directly reachable
            snapped_g = np.clip(lo + np.round((goal - lo) / self.grid_res) * self.grid_res, lo, hi)
            g_node = (float(snapped_g[0]), float(snapped_g[1]), float(snapped_g[2]))

        # 26-connectivity direction offsets
        res = self.grid_res
        directions = []
        for dx in (-res, 0.0, res):
            for dy in (-res, 0.0, res):
                for dz in (-res, 0.0, res):
                    if dx == 0.0 and dy == 0.0 and dz == 0.0:
                        continue
                    cost = float(np.sqrt(dx * dx + dy * dy + dz * dz))
                    directions.append((dx, dy, dz, cost))

        open_set: List[Tuple[float, float, Tuple[float, float, float]]] = []
        h_start = float(np.linalg.norm(np.array(s_node, dtype=np.float32) - goal))
        heapq.heappush(open_set, (h_start, 0.0, s_node))
        came_from: Dict[Tuple[float, float, float], Tuple[float, float, float]] = {}
        g_score: Dict[Tuple[float, float, float], float] = {s_node: 0.0}
        closed: set = set()
        explored: List[Tuple[float, float, float]] = []

        reached_node = None
        expansions = 0
        gx, gy, gz = float(goal[0]), float(goal[1]), float(goal[2])
        norm_obs = self._norm_obstacles
        bounds = self.bounds
        eff_margin = self.eff_margin
        x0, x1, y0, y1, z0, z1 = bounds
        vgrid = self._valid_grid
        vx_n, vy_n, vz_n = vgrid.shape if vgrid is not None else (0, 0, 0)
        inv_res = 1.0 / res

        while open_set and expansions < max_expansions:
            _, curr_g, curr_node = heapq.heappop(open_set)
            if curr_node in closed or curr_g > g_score.get(curr_node, float("inf")):
                continue
            closed.add(curr_node)

            expansions += 1
            explored.append(curr_node)
            cx, cy, cz = curr_node

            # Goal proximity check
            dist_to_g = math.sqrt((cx - gx) ** 2 + (cy - gy) ** 2 + (cz - gz) ** 2)
            if dist_to_g <= res * 2.0 and self.is_segment_valid(curr_node, goal):
                reached_node = curr_node
                break

            for dx, dy, dz, step_cost in directions:
                nx = round(cx + dx, 4)
                ny = round(cy + dy, 4)
                nz = round(cz + dz, 4)
                neighbor = (nx, ny, nz)
                if neighbor in closed:
                    continue
                if nx < x0 or nx > x1 or ny < y0 or ny > y1 or nz < z0 or nz > z1:
                    continue
                tentative_g = curr_g + step_cost
                if tentative_g >= g_score.get(neighbor, float("inf")):
                    continue

                if vgrid is not None:
                    ix = int(round((nx - x0) * inv_res))
                    iy = int(round((ny - y0) * inv_res))
                    iz = int(round((nz - z0) * inv_res))
                    if 0 <= ix < vx_n and 0 <= iy < vy_n and 0 <= iz < vz_n and abs((nx - x0) - ix * res) < 1e-2 and abs((ny - y0) - iy * res) < 1e-2 and abs((nz - z0) - iz * res) < 1e-2:
                        if not vgrid[ix, iy, iz]:
                            continue
                    elif not is_point_valid_3d(neighbor, norm_obs, bounds=bounds, margin=eff_margin):
                        continue
                elif not is_point_valid_3d(neighbor, norm_obs, bounds=bounds, margin=eff_margin):
                    continue

                # Corner-clipping protection: ensure diagonal transitions do not clip obstacle corners
                if segment_intersects_any_obstacle_3d(curr_node, neighbor, norm_obs, margin=eff_margin):
                    continue

                came_from[neighbor] = curr_node
                g_score[neighbor] = tentative_g
                h_score = math.sqrt((nx - gx) ** 2 + (ny - gy) ** 2 + (nz - gz) ** 2)
                heapq.heappush(open_set, (tentative_g + h_score, tentative_g, neighbor))

        self.last_expansions = expansions
        self.last_explored = explored

        if reached_node is None:
            # Route genuinely blocked: return None (never fake a path through obstacles)
            dt = (time.perf_counter() - t0) * 1000.0
            self.last_planning_time_ms = dt
            return None, dt, explored

        # Reconstruct path
        path = [goal]
        curr = reached_node
        while curr in came_from:
            path.append(np.array(curr, dtype=np.float32))
            curr = came_from[curr]
        path.append(np.asarray(s_node, dtype=np.float32))
        path.append(start)
        path.reverse()

        # Deduplicate consecutive identical points
        dedup = [path[0]]
        for pt in path[1:]:
            if float(np.linalg.norm(pt - dedup[-1])) > 1e-4:
                dedup.append(pt)
        path = dedup

        # Line-of-sight shortcutting / smoothing using analytical collision guarantees
        smoothed = [path[0]]
        i = 0
        while i < len(path) - 1:
            furthest = i + 1
            for j in range(len(path) - 1, i + 1, -1):
                if self.is_segment_valid(path[i], path[j]):
                    furthest = j
                    break
            smoothed.append(path[furthest])
            i = furthest

        dt = (time.perf_counter() - t0) * 1000.0
        self.last_planning_time_ms = dt
        self.last_query_time_ms = dt
        if not all(self.is_segment_valid(a, b) for a, b in zip(smoothed, smoothed[1:])):
            return None, dt, explored
        return smoothed, dt, explored

    def plan_path_with_time(self, start: np.ndarray, goal: np.ndarray) -> Tuple[Optional[List[np.ndarray]], float]:
        path, dt, _ = self.plan_path_with_details(start, goal)
        return path, dt

    def plan_path(self, start: np.ndarray, goal: np.ndarray) -> Optional[List[np.ndarray]]:
        path, _, _ = self.plan_path_with_details(start, goal)
        return path


class PurePursuit3DController:
    """
    Classical 3D Pure Pursuit Trajectory Tracking Controller.
    - Tracks an ordered sequence of 3D global waypoints.
    - Lookahead target search along path polyline.
    - Enforces maximum flight velocity v_max and smooth terminal deceleration.
    - Waypoint progression with acceptance radius and stall detection.
    """
    def __init__(
        self,
        waypoints: List[np.ndarray],
        v_max: float = 5.0,
        lookahead_dist: float = 8.0,
        acceptance_radius: float = 2.0,
        decel_dist: float = 8.0,
        a_max: float = 2.0,
    ):
        self.waypoints = [np.array(wp, dtype=np.float32) for wp in (waypoints or [])]
        self.v_max = float(v_max)
        self.lookahead_dist = float(lookahead_dist)
        self.acceptance_radius = float(acceptance_radius)
        self.decel_dist = float(decel_dist)
        self.a_max = float(a_max)
        self.active_wp_idx = 0
        self.consecutive_stalls = 0
        self.polyline = PrecomputedPolyline(self.waypoints) if len(self.waypoints) >= 2 else None

    def reset_tracking(self, new_waypoints: List[np.ndarray]):
        """Resets tracked polyline waypoints after safe replanning."""
        self.waypoints = [np.array(wp, dtype=np.float32) for wp in (new_waypoints or [])]
        self.active_wp_idx = 0
        self.consecutive_stalls = 0
        self.polyline = PrecomputedPolyline(self.waypoints) if len(self.waypoints) >= 2 else None

    def step(self, current_pos: np.ndarray, dt: float = 0.5) -> Tuple[np.ndarray, np.ndarray, int, str]:
        """
        Executes one pure pursuit control cycle.
        Returns:
            (next_pos, commanded_velocity, active_waypoint_index, status)
        """
        current_pos = np.asarray(current_pos, dtype=np.float32)
        if not self.waypoints or len(self.waypoints) < 2:
            return current_pos, np.zeros(3, dtype=np.float32), 0, "NO_PATH_FOUND"

        final_wp = self.waypoints[-1]
        dist_to_final = float(np.linalg.norm(current_pos - final_wp))
        if dist_to_final <= self.acceptance_radius:
            return current_pos, np.zeros(3, dtype=np.float32), len(self.waypoints) - 1, "GOAL_REACHED"

        # Advance active waypoint using along-track progression and acceptance radius
        while self.active_wp_idx < len(self.waypoints) - 1:
            w_curr = self.waypoints[self.active_wp_idx]
            w_prev = self.waypoints[max(0, self.active_wp_idx - 1)]
            seg = w_curr - w_prev
            seg_len = float(np.linalg.norm(seg))
            d_curr_wp = float(np.linalg.norm(current_pos - w_curr))

            passed = False
            if seg_len > 1e-4:
                u_seg = seg / seg_len
                passed = float(np.dot(current_pos - w_curr, u_seg)) >= -1.0

            if d_curr_wp <= max(8.0, self.acceptance_radius) or passed:
                self.active_wp_idx += 1
            else:
                break

        # Search forward along polyline for lookahead target point
        target_pt = self.waypoints[self.active_wp_idx]
        for w in range(self.active_wp_idx, len(self.waypoints)):
            d_w = float(np.linalg.norm(self.waypoints[w] - current_pos))
            if d_w >= self.lookahead_dist:
                target_pt = self.waypoints[w]
                break
            target_pt = self.waypoints[w]

        vec_to_target = target_pt - current_pos
        dist_to_target = float(np.linalg.norm(vec_to_target))

        if dist_to_target < 1e-4:
            v_cmd = np.zeros(3, dtype=np.float32)
        else:
            dir_unit = vec_to_target / dist_to_target
            # Smooth kinematic terminal deceleration so UAV enters goal zone within a_max
            if dist_to_final < self.decel_dist:
                d_rem_brake = max(0.0, dist_to_final - 0.85 * self.acceptance_radius)
                v_brake = math.sqrt(max(0.0, 2.0 * 0.8 * self.a_max * d_rem_brake))
                speed = min(self.v_max, max(0.15 * self.v_max, min(self.v_max * (dist_to_final / max(1e-4, self.decel_dist)), v_brake)))
            else:
                speed = self.v_max
            v_cmd = dir_unit * min(speed, dist_to_target / max(1e-6, dt))

        displacement = v_cmd * dt
        next_pos = current_pos + displacement

        # Stall detection: if commanded progress is negligible despite not reaching goal
        progress = float(np.linalg.norm(displacement))
        if progress < 0.1 and dist_to_final > self.acceptance_radius:
            self.consecutive_stalls += 1
        else:
            self.consecutive_stalls = 0

        status = "CONTROLLER_STALLED" if self.consecutive_stalls >= 5 else "PATH_FOUND"
        return next_pos, v_cmd, self.active_wp_idx, status

class AStarBaseline:
    """Navigation-only Deterministic 3D A* / HPA* + Pure Pursuit Baseline.

    Executes global planning (flat 3D A* or portal-based 3D HPA*), 3D Pure
    Pursuit tracking, and safe continuous replanning synchronously over all UAVs.
    Matches the exact reference path & tracking execution order of
    `AStarGuidedEnv(residual_weight=0.0)` so zero-residual ablations agree
    bit-for-bit.
    """

    def __init__(
        self,
        env: Optional[Any] = None,
        obstacles: Optional[list] = None,
        bounds: Tuple[float, float, float, float, float, float] = (0.0, 200.0, 0.0, 200.0, 0.0, 100.0),
        grid_res: float = 5.0,
        region_size: float = 25.0,
        d_safe: float = 5.0,
        obstacle_margin: float = 2.0,
        planner_type: str = "astar",
        defer_initial_plan: bool = False,
    ):
        self.env = env
        self.planner_type = str(planner_type).lower()
        self.bounds = tuple(bounds)
        self.grid_res = float(grid_res)
        self.region_size = float(region_size)
        self.d_safe = float(d_safe)
        self.obstacle_margin = float(obstacle_margin)
        self.raw_obs = list(obstacles or [])

        self.planner: Optional[Any] = None
        self.controllers: Dict[int, PurePursuit3DController] = {}
        self.global_paths: Dict[int, List[np.ndarray]] = {}
        self.cached_paths: Dict[int, Optional[List[np.ndarray]]] = {}
        self.path_valid: Dict[int, bool] = {}
        self.planned_path_lengths: Dict[int, float] = {}
        self.planning_times_ms: Dict[int, float] = {}
        self.planning_times: Dict[int, float] = {}
        self.cached_query_times_ms: Dict[int, float] = {}
        self.replanning_times_ms: Dict[int, float] = {}
        self.cold_start_prep_ms: float = 0.0
        self.graph_memory_bytes: int = 0
        self.static_cache_hit: bool = False
        self.abstract_expansions: Dict[int, int] = {}
        self.fine_expansions: Dict[int, int] = {}
        self.planning_fallbacks: Dict[int, bool] = {}
        self.region_routes: Dict[int, List[Tuple[int, int, int]]] = {}
        self.abstract_paths: Dict[int, List[np.ndarray]] = {}
        self.portals_used: Dict[int, List[np.ndarray]] = {}
        self.replanning_counts: Dict[int, int] = {}
        self.stall_counters: Dict[int, int] = {}
        self.reference_actions: Dict[int, np.ndarray] = {}
        self.reference_disps: Dict[int, np.ndarray] = {}
        self.active_wp_indices: Dict[int, int] = {}
        self.tracker_statuses: Dict[int, str] = {}
        self._prev_positions: Dict[int, np.ndarray] = {}
        self._initialized = False
        self._init_signature: Optional[Tuple[Any, ...]] = None
        self._last_step_seen = -1

        if env is not None and not defer_initial_plan:
            self.reset()
        elif env is None:
            self.planner = self._build_planner(self.raw_obs)

    def _current_signature(self) -> Tuple[Any, ...]:
        n = self.env.num_uavs
        pos_sig = tuple(round(float(x), 4) for j in range(n) for x in self.env.positions[j])
        goal_sig = tuple(round(float(x), 4) for j in range(n) for x in self.env.stations[j])
        obs_len = len(getattr(self.env, "active_obstacles", self.env.cfg.airspace.obstacles))
        return (pos_sig, goal_sig, obs_len)

    def _build_planner(
        self,
        obs_list: list,
        d_safe_override: Optional[float] = None,
        margin_override: Optional[float] = None,
    ):
        d_safe_val = self.d_safe if d_safe_override is None else float(d_safe_override)
        margin_val = self.obstacle_margin if margin_override is None else float(margin_override)
        if self.planner_type == "hpa":
            from models.hpa import HierarchicalAStar

            max_abs = self.env.cfg.planner.max_abstract_expansions if self.env is not None else 20000
            max_fine = self.env.cfg.planner.max_fine_expansions if self.env is not None else 50000
            return HierarchicalAStar(
                obstacles=obs_list,
                bounds=self.bounds,
                grid_res=self.grid_res,
                region_size=self.region_size,
                d_safe=d_safe_val,
                obstacle_margin=margin_val,
                max_abstract_expansions=max_abs,
                max_fine_expansions=max_fine,
            )
        return AStar3DPlanner(
            obstacles=obs_list,
            bounds=self.bounds,
            grid_res=self.grid_res,
            d_safe=d_safe_val,
            obstacle_margin=margin_val,
        )

    def _plan_single_uav(self, obs_list: list, start: np.ndarray, goal: np.ndarray) -> Dict[str, Any]:
        t0 = time.perf_counter()
        waypoints, _, explored = self.planner.plan_path_with_details(start, goal)
        abs_exp = int(getattr(self.planner, "abstract_expansions", 0))
        fine_exp = int(getattr(self.planner, "fine_expansions", getattr(self.planner, "last_expansions", 0)))
        used_fallback = bool(getattr(self.planner, "used_fallback", False))
        region_route = list(getattr(self.planner, "region_route", []))
        abstract_path = [np.copy(p) for p in getattr(self.planner, "abstract_path", [])]
        portals_used = [np.copy(p) for p in getattr(self.planner, "portals_used", [])]

        if waypoints is None:
            tight_planner = self._build_planner(obs_list, d_safe_override=0.0, margin_override=self.obstacle_margin)
            waypoints, _, explored = tight_planner.plan_path_with_details(start, goal)
            abs_exp += int(getattr(tight_planner, "abstract_expansions", 0))
            fine_exp += int(getattr(tight_planner, "fine_expansions", getattr(tight_planner, "last_expansions", 0)))
            used_tight_margin = bool(waypoints is not None)
            used_fallback = bool(used_fallback or used_tight_margin or getattr(tight_planner, "used_fallback", False))
            if waypoints is not None:
                region_route = list(getattr(tight_planner, "region_route", []))
                abstract_path = [np.copy(p) for p in getattr(tight_planner, "abstract_path", [])]
                portals_used = [np.copy(p) for p in getattr(tight_planner, "portals_used", [])]

        dt_ms = (time.perf_counter() - t0) * 1000.0
        path_valid = waypoints is not None and len(waypoints) >= 2
        planned_len = (
            float(sum(np.linalg.norm(b - a) for a, b in zip(waypoints, waypoints[1:])))
            if path_valid
            else 0.0
        )
        return {
            "waypoints": waypoints if path_valid else [],
            "path_valid": path_valid,
            "planned_length": planned_len,
            "planning_time_ms": dt_ms,
            "abstract_expansions": abs_exp,
            "fine_expansions": fine_exp,
            "used_fallback": used_fallback,
            "region_route": region_route,
            "abstract_path": abstract_path,
            "portals_used": portals_used,
            "explored_nodes": explored,
        }

    def _init_controllers(self) -> None:
        p_cfg = self.env.cfg.physics
        pl_cfg = self.env.cfg.planner
        self.bounds = tuple(self.env.bounds)
        self.grid_res = float(pl_cfg.voxel_resolution)
        self.region_size = float(pl_cfg.region_size)
        self.d_safe = float(p_cfg.d_safe)
        self.obstacle_margin = float(p_cfg.obstacle_margin)
        obs_list = list(getattr(self.env, "active_obstacles", self.env.cfg.airspace.obstacles))
        self.raw_obs = obs_list
        self.planner = self._build_planner(obs_list)
        self.cold_start_prep_ms = float(getattr(self.planner, "cold_start_prep_ms", 0.0))
        self.graph_memory_bytes = int(getattr(self.planner, "graph_memory_bytes", 0))
        self.static_cache_hit = bool(
            getattr(self.planner, "static_graph_hit", getattr(self.planner, "static_grid_hit", False))
        )

        self.controllers = {}
        self.global_paths = {}
        self.cached_paths = {}
        self.path_valid = {}
        self.planned_path_lengths = {}
        self.planning_times_ms = {}
        self.planning_times = {}
        self.cached_query_times_ms = {}
        self.replanning_times_ms = {j: 0.0 for j in range(self.env.num_uavs)}
        self.abstract_expansions = {}
        self.fine_expansions = {}
        self.planning_fallbacks = {}
        self.region_routes = {}
        self.abstract_paths = {}
        self.portals_used = {}
        self.replanning_counts = {j: 0 for j in range(self.env.num_uavs)}
        self.stall_counters = {j: 0 for j in range(self.env.num_uavs)}
        self.reference_actions = {}
        self.reference_disps = {}
        self.active_wp_indices = {}
        self.tracker_statuses = {}
        self._prev_positions = {}
        self.last_step_replan_ms: float = 0.0
        self.last_tracker_time_ms: float = 0.0

        for j in range(self.env.num_uavs):
            res = self._plan_single_uav(obs_list, self.env.positions[j], self.env.stations[j])
            self.global_paths[j] = res["waypoints"]
            self.cached_paths[j] = res["waypoints"] if res["path_valid"] else None
            self.path_valid[j] = res["path_valid"]
            self.planned_path_lengths[j] = res["planned_length"]
            self.planning_times_ms[j] = res["planning_time_ms"]
            self.planning_times[j] = res["planning_time_ms"]
            self.cached_query_times_ms[j] = res["planning_time_ms"]
            self.abstract_expansions[j] = res["abstract_expansions"]
            self.fine_expansions[j] = res["fine_expansions"]
            self.planning_fallbacks[j] = res["used_fallback"]
            self.region_routes[j] = res["region_route"]
            self.abstract_paths[j] = res["abstract_path"]
            self.portals_used[j] = res["portals_used"]
            self.controllers[j] = PurePursuit3DController(
                waypoints=res["waypoints"],
                v_max=p_cfg.v_max,
                lookahead_dist=pl_cfg.lookahead_dist,
                acceptance_radius=p_cfg.reach_tolerance,
                decel_dist=pl_cfg.decel_dist,
                a_max=p_cfg.a_max,
            )

        self._refresh_reference_commands()
        self._prev_positions = {j: np.copy(self.env.positions[j]) for j in range(self.env.num_uavs)}
        self._initialized = True
        self._init_signature = self._current_signature()
        self._last_step_seen = self.env.current_step

    def _refresh_reference_commands(self) -> None:
        dt = self.env.cfg.physics.delta_t
        v_max = max(1e-6, float(self.env.cfg.physics.v_max))
        reach_tol = self.env.cfg.physics.reach_tolerance
        for j in range(self.env.num_uavs):
            pos = self.env.positions[j]
            dist_goal = float(np.linalg.norm(pos - self.env.stations[j]))
            if self.env.arrived_flags.get(j, False) or dist_goal <= reach_tol:
                self.reference_actions[j] = np.zeros(3, dtype=np.float32)
                self.reference_disps[j] = np.zeros(3, dtype=np.float32)
                self.active_wp_indices[j] = max(0, len(self.controllers[j].waypoints) - 1)
                self.tracker_statuses[j] = "GOAL_REACHED"
                continue
            if not self.path_valid[j] or len(self.controllers[j].waypoints) < 2:
                self.reference_actions[j] = np.zeros(3, dtype=np.float32)
                self.reference_disps[j] = np.zeros(3, dtype=np.float32)
                self.active_wp_indices[j] = 0
                self.tracker_statuses[j] = "NO_PATH_FOUND"
                continue
            _, cmd_vel, wp_idx, trk_status = self.controllers[j].step(pos, dt=dt)
            self.reference_actions[j] = np.clip(cmd_vel / v_max, -1.0, 1.0).astype(np.float32)
            self.reference_disps[j] = (cmd_vel * dt).astype(np.float32)
            self.active_wp_indices[j] = int(wp_idx)
            self.tracker_statuses[j] = trk_status

    def _maybe_replan_uav(self, j: int) -> None:
        if self.env.arrived_flags.get(j, False):
            return
        pos = self.env.positions[j]
        wps = self.controllers[j].waypoints
        dev = 0.0
        if self.path_valid[j] and len(wps) >= 2:
            dev, _ = compute_path_deviation_and_remaining(
                pos, wps, self.active_wp_indices[j], polyline=self.controllers[j].polyline
            )

        pl_cfg = self.env.cfg.planner
        need_replan = (
            (self.path_valid[j] and dev > pl_cfg.replan_deviation_threshold)
            or (self.tracker_statuses.get(j) == "CONTROLLER_STALLED")
            or (self.stall_counters[j] >= pl_cfg.stall_steps_threshold)
        )
        if not need_replan:
            return

        obs_list = list(getattr(self.env, "active_obstacles", self.env.cfg.airspace.obstacles))
        res = self._plan_single_uav(obs_list, pos, self.env.stations[j])
        self.replanning_counts[j] += 1
        self.replanning_times_ms[j] += res["planning_time_ms"]
        self.last_step_replan_ms += float(res["planning_time_ms"])
        self.planning_times_ms[j] += res["planning_time_ms"]
        self.planning_times[j] = self.planning_times_ms[j]
        self.abstract_expansions[j] += res["abstract_expansions"]
        self.fine_expansions[j] += res["fine_expansions"]
        self.planning_fallbacks[j] = self.planning_fallbacks[j] or res["used_fallback"]
        self.stall_counters[j] = 0

        if res["path_valid"]:
            self.global_paths[j] = res["waypoints"]
            self.cached_paths[j] = res["waypoints"]
            self.path_valid[j] = True
            self.controllers[j].reset_tracking(res["waypoints"])
            self.region_routes[j] = res["region_route"]
            self.abstract_paths[j] = res["abstract_path"]
            self.portals_used[j] = res["portals_used"]
        else:
            self.global_paths[j] = []
            self.cached_paths[j] = None
            self.path_valid[j] = False
            self.controllers[j].reset_tracking([])

    def reset(self, seed: Optional[int] = None) -> None:
        self._initialized = False
        self._init_signature = None
        self._last_step_seen = -1
        if self.env is not None:
            self._init_controllers()

    def select_actions(self, obs_dict: Dict[int, np.ndarray]) -> Dict[int, np.ndarray]:
        self.last_step_replan_ms = 0.0
        if (
            not self._initialized
            or self.env.current_step < self._last_step_seen
            or (self.env.current_step == 0 and self._current_signature() != self._init_signature)
        ):
            self._init_controllers()
        elif self.env.current_step > self._last_step_seen:
            # Update stall counters, trigger replanning, and advance tracker commands
            for j in range(self.env.num_uavs):
                exec_disp = (self.env.positions[j] - self._prev_positions[j]).astype(np.float32)
                if not self.env.arrived_flags.get(j, False) and self.path_valid.get(j, False):
                    if float(np.linalg.norm(exec_disp)) < 0.1 and float(np.linalg.norm(self.reference_disps[j])) > 0.3:
                        self.stall_counters[j] += 1
                    else:
                        self.stall_counters[j] = 0
                else:
                    self.stall_counters[j] = 0
                self._maybe_replan_uav(j)
                self._prev_positions[j] = np.copy(self.env.positions[j])
            t_tr0 = time.perf_counter()
            self._refresh_reference_commands()
            self.last_tracker_time_ms = (time.perf_counter() - t_tr0) * 1000.0
            self._last_step_seen = self.env.current_step
        else:
            self.last_tracker_time_ms = 0.0

        return {j: np.copy(self.reference_actions[j]) for j in range(self.env.num_uavs)}

    def simulate_trajectory(
        self,
        start: np.ndarray,
        target: np.ndarray,
        obstacles: Optional[list] = None,
        bounds: Optional[Tuple[float, float, float, float, float, float]] = None,
        d_safe: float = 5.0,
        obstacle_margin: float = 2.0,
        v_max: float = 5.0,
        delta_t: float = 0.5,
        reach_tolerance: float = 2.0,
        max_steps: int = 160,
        lookahead_dist: float = 8.0,
        decel_dist: float = 8.0,
    ) -> Dict[str, Any]:
        """Single-UAV planner + Pure Pursuit diagnostic rollout helper."""
        start = np.asarray(start, dtype=np.float32)
        target = np.asarray(target, dtype=np.float32)
        use_bounds = bounds or self.bounds
        use_obstacles = list(obstacles) if obstacles is not None else list(self.raw_obs)

        if self.planner_type == "hpa":
            from models.hpa import HierarchicalAStar

            planner = HierarchicalAStar(
                obstacles=use_obstacles,
                bounds=use_bounds,
                grid_res=self.grid_res,
                region_size=self.region_size,
                d_safe=d_safe,
                obstacle_margin=obstacle_margin,
            )
        else:
            planner = AStar3DPlanner(
                obstacles=use_obstacles,
                bounds=use_bounds,
                grid_res=self.grid_res,
                d_safe=d_safe,
                obstacle_margin=obstacle_margin,
            )

        path_3d, t_plan, exp_list = planner.plan_path_with_details(start, target)
        explored_nodes = [[float(p[0]), float(p[1]), float(p[2])] for p in exp_list[:600]]
        path_coords = [start.tolist()]

        if path_3d is None or len(path_3d) < 2:
            return {
                "status": "NO_PATH_FOUND",
                "planner": self.planner_type,
                "path": path_coords,
                "explored_nodes": explored_nodes,
                "total_path_length": 0.0,
                "planning_time_ms": round(t_plan, 2),
                "min_clearance": round(compute_min_clearance(start, use_obstacles, obstacle_margin), 2),
                "steps_count": 0,
            }

        tracker = PurePursuit3DController(
            waypoints=path_3d,
            v_max=v_max,
            lookahead_dist=lookahead_dist,
            acceptance_radius=reach_tolerance,
            decel_dist=decel_dist,
        )
        safety = SafetyFilter(
            obstacles=use_obstacles,
            d_safe=d_safe,
            obstacle_margin=obstacle_margin,
            bounds=use_bounds,
        )

        curr_pos = np.copy(start)
        status = "TIMEOUT"
        for _ in range(max_steps):
            if float(np.linalg.norm(curr_pos - target)) <= reach_tolerance:
                status = "GOAL_REACHED"
                break
            next_pos, _, _, trk_status = tracker.step(curr_pos, dt=delta_t)
            safe_dict, _ = safety.filter_trajectories({0: next_pos}, {0: curr_pos}, enable_filter=True)
            curr_pos = safe_dict[0]
            path_coords.append(curr_pos.tolist())
            if trk_status == "GOAL_REACHED" or float(np.linalg.norm(curr_pos - target)) <= reach_tolerance:
                status = "GOAL_REACHED"
                break

        p_arr = np.array(path_coords, dtype=np.float32)
        total_len = float(np.sum(np.linalg.norm(np.diff(p_arr, axis=0), axis=1))) if len(p_arr) > 1 else 0.0
        min_overall = min((compute_min_clearance(p, use_obstacles, obstacle_margin) for p in p_arr), default=50.0)
        return {
            "status": status,
            "planner": self.planner_type,
            "path": path_coords,
            "explored_nodes": explored_nodes,
            "total_path_length": round(total_len, 2),
            "planning_time_ms": round(t_plan, 2),
            "min_clearance": round(float(min_overall), 2),
            "steps_count": len(path_coords) - 1,
        }


class HPABaseline(AStarBaseline):
    """Portal-based 3D HPA* + Pure Pursuit navigation baseline."""

    def __init__(
        self,
        env: Optional[Any] = None,
        obstacles: Optional[list] = None,
        bounds: Tuple[float, float, float, float, float, float] = (0.0, 200.0, 0.0, 200.0, 0.0, 100.0),
        grid_res: float = 5.0,
        region_size: float = 25.0,
        d_safe: float = 5.0,
        obstacle_margin: float = 2.0,
        defer_initial_plan: bool = False,
    ):
        super().__init__(
            env=env,
            obstacles=obstacles,
            bounds=bounds,
            grid_res=grid_res,
            region_size=region_size,
            d_safe=d_safe,
            obstacle_margin=obstacle_margin,
            planner_type="hpa",
            defer_initial_plan=defer_initial_plan,
        )


class HybridAStarMAPPONavigator:
    """Hierarchical Global Planner (HPA* or Flat A*) + Pure Pursuit + MAPPO Residual Policy.

    When operating inside `AStarGuidedEnv`, queries the loaded MAPPO actor directly
    so `AStarGuidedEnv.step` combines Pure Pursuit reference commands with bounded
    residual corrections. Also supports wrapping plain `MultiUAVEnv` if guided
    path observations are constructed externally or planner_type is specified.
    """

    def __init__(
        self,
        env: Optional[Any] = None,
        mappo_agent: Optional[Any] = None,
        obstacles: Optional[list] = None,
        bounds: Tuple[float, float, float, float, float, float] = (0.0, 200.0, 0.0, 200.0, 0.0, 100.0),
        planner_type: str = "hpa",
        lookahead: float = 8.0,
        residual_weight: float = 1.0,
        residual_max_ratio: float = 0.35,
        apply_terminal_damping: bool = True,
        d_safe: float = 5.0,
        obstacle_margin: float = 2.0,
        v_max: float = 5.0,
        delta_t: float = 0.5,
        reach_tolerance: float = 2.0,
    ):
        self.env = env
        self.mappo_agent = mappo_agent
        self.planner_type = str(planner_type).lower()
        self.lookahead = float(lookahead)
        self.residual_weight = float(residual_weight)
        self.residual_max_ratio = float(residual_max_ratio)
        self.apply_terminal_damping = bool(apply_terminal_damping)
        self.bounds = tuple(bounds)
        self.d_safe = float(d_safe)
        self.margin = float(obstacle_margin)
        self.v_max = float(v_max)
        self.delta_t = float(delta_t)
        self.reach_tolerance = float(reach_tolerance)
        self.raw_obs = list(obstacles or [])
        self._fallback_baseline: Optional[AStarBaseline] = None

        if env is not None:
            self.reset()

    def reset(self, seed: Optional[int] = None) -> None:
        if self.env is None:
            return
        self.bounds = tuple(self.env.bounds)
        self.raw_obs = list(getattr(self.env, "active_obstacles", self.env.cfg.airspace.obstacles))
        self.d_safe = float(self.env.cfg.physics.d_safe)
        self.margin = float(self.env.cfg.physics.obstacle_margin)
        self.v_max = float(self.env.cfg.physics.v_max)
        self.delta_t = float(self.env.cfg.physics.delta_t)
        self.reach_tolerance = float(self.env.cfg.physics.reach_tolerance)
        if not hasattr(self.env, "reference_disps"):
            self._fallback_baseline = AStarBaseline(
                env=self.env,
                planner_type=self.planner_type,
            )

    def select_actions(self, obs: Dict[int, np.ndarray], deterministic: bool = True) -> Dict[int, np.ndarray]:
        import torch

        actions: Dict[int, np.ndarray] = {}
        is_guided_env = self.env is not None and hasattr(self.env, "reference_disps")

        if self.mappo_agent is None:
            if is_guided_env:
                return {j: np.zeros(3, dtype=np.float32) for j in range(self.env.num_uavs)}
            if self._fallback_baseline is None and self.env is not None:
                self._fallback_baseline = AStarBaseline(env=self.env, planner_type=self.planner_type)
            return self._fallback_baseline.select_actions(obs) if self._fallback_baseline else {}

        actor = self.mappo_agent.actor
        device = self.mappo_agent.device

        for j in range(self.env.num_uavs):
            obs_j = np.asarray(obs[j], dtype=np.float32)
            expected_dim = getattr(actor, "obs_dim", obs_j.shape[0])
            if obs_j.shape[0] != expected_dim:
                raise ValueError(
                    f"Observation dimension mismatch for UAV {j}: env provides {obs_j.shape[0]} dims, "
                    f"checkpoint actor requires {expected_dim} dims."
                )
            t_obs = torch.tensor(obs_j, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                act_move, _ = actor.sample_action(t_obs, deterministic=deterministic)
            raw_corr = act_move.squeeze(0).cpu().numpy().astype(np.float32)
            actions[j] = raw_corr

        return actions

