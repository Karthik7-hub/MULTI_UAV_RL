"""3D RRT* (Rapidly-exploring Random Tree Star) Path Planner & Baseline.

Navigation-only implementation supporting finite-height cylinders and 3D spheres
with continuous segment collision verification via `env.geometry`, full-3D
airspace sampling, continuous rewiring, Pure Pursuit trajectory tracking, and
navigation-only multi-UAV execution. Zero MEC / offloading dependencies.
"""

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from env.geometry import (
    NormalizedObstacle,
    is_point_valid_3d,
    normalize_obstacles,
    segment_intersects_any_obstacle_3d,
)
from env.observation_builder import compute_path_deviation_and_remaining
from env.safety_filter import SafetyFilter, compute_min_clearance
from models.astar import PurePursuit3DController


class RRTStarNode:
    def __init__(self, pos: np.ndarray, parent: Optional["RRTStarNode"] = None, cost: float = 0.0):
        self.pos = np.array(pos, dtype=np.float32)
        self.parent = parent
        self.cost = float(cost)


class RRTStar3DPlanner:
    """Asymptotically optimal 3D RRT* planner with continuous obstacle validation."""

    def __init__(
        self,
        obstacles: Sequence[Any],
        bounds: Tuple[float, float, float, float, float, float] = (0.0, 200.0, 0.0, 200.0, 0.0, 100.0),
        step_size: float = 8.0,
        search_radius: float = 24.0,
        max_iters: int = 600,
        goal_sample_rate: float = 0.15,
        d_safe: float = 8.0,
        obstacle_margin: float = 2.0,
    ):
        self.obstacles: List[Any] = list(obstacles)
        self.norm_obstacles: Tuple[NormalizedObstacle, ...] = normalize_obstacles(self.obstacles)
        self.bounds = bounds
        self.x_min, self.x_max, self.y_min, self.y_max, self.z_min, self.z_max = bounds
        self.step_size = float(step_size)
        self.search_radius = float(search_radius)
        self.max_iters = int(max_iters)
        self.goal_sample_rate = float(goal_sample_rate)
        self.eff_margin = (float(d_safe) / 2.0) + float(obstacle_margin)
        self.last_nodes: List[List[float]] = []
        self.last_planning_time_ms: float = 0.0
        self.last_expansions: int = 0

    def is_point_valid(self, pos: np.ndarray) -> bool:
        return is_point_valid_3d(
            pos,
            self.norm_obstacles,
            bounds=self.bounds,
            margin=self.eff_margin,
        )

    def is_segment_valid(self, p1: np.ndarray, p2: np.ndarray) -> bool:
        if not self.is_point_valid(p1) or not self.is_point_valid(p2):
            return False
        return not segment_intersects_any_obstacle_3d(
            p1, p2, self.norm_obstacles, margin=self.eff_margin
        )

    def _shortcut_path(self, path: List[np.ndarray]) -> List[np.ndarray]:
        if len(path) <= 2:
            return path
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
        return smoothed

    def plan_path_with_details(
        self,
        start: np.ndarray,
        goal: np.ndarray,
        seed: Optional[int] = None,
    ) -> Tuple[Optional[List[np.ndarray]], float, List[Tuple[float, float, float]]]:
        t0 = time.perf_counter()
        start = np.asarray(start, dtype=np.float32)
        goal = np.asarray(goal, dtype=np.float32)

        if not self.is_point_valid(start) or not self.is_point_valid(goal):
            dt = (time.perf_counter() - t0) * 1000.0
            self.last_planning_time_ms = dt
            self.last_nodes = []
            self.last_expansions = 0
            return None, dt, []

        if self.is_segment_valid(start, goal):
            dt = (time.perf_counter() - t0) * 1000.0
            self.last_planning_time_ms = dt
            self.last_nodes = [start.tolist(), goal.tolist()]
            self.last_expansions = 1
            return [start, goal], dt, []

        rng = np.random.RandomState(42 if seed is None else int(seed))
        nodes: List[RRTStarNode] = [RRTStarNode(start, parent=None, cost=0.0)]
        goal_node: Optional[RRTStarNode] = None
        min_cost = float("inf")

        for _ in range(self.max_iters):
            if rng.rand() < self.goal_sample_rate:
                rnd_pos = np.copy(goal)
            else:
                rnd_pos = np.array([
                    rng.uniform(self.x_min, self.x_max),
                    rng.uniform(self.y_min, self.y_max),
                    rng.uniform(self.z_min, self.z_max),
                ], dtype=np.float32)

            nearest_node = min(nodes, key=lambda n: float(np.linalg.norm(n.pos - rnd_pos)))
            dir_vec = rnd_pos - nearest_node.pos
            dist = float(np.linalg.norm(dir_vec))
            if dist < 1e-4:
                continue

            step_len = min(dist, self.step_size)
            new_pos = (nearest_node.pos + (dir_vec / dist) * step_len).astype(np.float32)
            if not self.is_segment_valid(nearest_node.pos, new_pos):
                continue

            best_parent = nearest_node
            new_cost = nearest_node.cost + step_len
            near_nodes: List[Tuple[RRTStarNode, float]] = []
            for node in nodes:
                d = float(np.linalg.norm(node.pos - new_pos))
                if d <= self.search_radius:
                    near_nodes.append((node, d))
                    if node.cost + d < new_cost and self.is_segment_valid(node.pos, new_pos):
                        new_cost = node.cost + d
                        best_parent = node

            new_node = RRTStarNode(new_pos, parent=best_parent, cost=new_cost)
            nodes.append(new_node)

            # Rewire nearby tree nodes
            for node, d in near_nodes:
                if new_cost + d < node.cost and self.is_segment_valid(new_pos, node.pos):
                    node.parent = new_node
                    node.cost = new_cost + d

            # Attempt connection directly to goal whenever within reach/LOS
            d_to_goal = float(np.linalg.norm(new_pos - goal))
            if d_to_goal <= self.search_radius and (new_cost + d_to_goal < min_cost):
                if self.is_segment_valid(new_pos, goal):
                    goal_node = RRTStarNode(goal, parent=new_node, cost=new_cost + d_to_goal)
                    min_cost = goal_node.cost

        self.last_nodes = [n.pos.tolist() for n in nodes]
        self.last_expansions = len(nodes)
        explored = [(float(n.pos[0]), float(n.pos[1]), float(n.pos[2])) for n in nodes]

        # Strict validity check: never connect through an obstacle on failure
        if goal_node is None:
            best_cand = None
            best_cand_cost = float("inf")
            for n in nodes:
                d_g = float(np.linalg.norm(n.pos - goal))
                if n.cost + d_g < best_cand_cost and self.is_segment_valid(n.pos, goal):
                    best_cand = n
                    best_cand_cost = n.cost + d_g
            if best_cand is not None:
                goal_node = RRTStarNode(goal, parent=best_cand, cost=best_cand_cost)

        if goal_node is None:
            dt = (time.perf_counter() - t0) * 1000.0
            self.last_planning_time_ms = dt
            return None, dt, explored

        path: List[np.ndarray] = []
        curr: Optional[RRTStarNode] = goal_node
        while curr is not None:
            path.append(curr.pos)
            curr = curr.parent
        path.reverse()
        path = self._shortcut_path(path)

        dt = (time.perf_counter() - t0) * 1000.0
        self.last_planning_time_ms = dt
        return path, dt, explored

    def plan_path(
        self,
        start: np.ndarray,
        goal: np.ndarray,
        seed: Optional[int] = None,
    ) -> Tuple[Optional[List[np.ndarray]], float]:
        path, dt, _ = self.plan_path_with_details(start, goal, seed=seed)
        return path, dt


class RRTStarBaseline:
    """Navigation-only 3D RRT* + Pure Pursuit multi-UAV baseline."""

    def __init__(
        self,
        env: Optional[Any] = None,
        obstacles: Optional[Sequence[Any]] = None,
        bounds: Tuple[float, float, float, float, float, float] = (0.0, 200.0, 0.0, 200.0, 0.0, 100.0),
        step_size: float = 8.0,
        search_radius: float = 24.0,
        max_iters: int = 600,
        goal_sample_rate: float = 0.15,
        d_safe: float = 5.0,
        obstacle_margin: float = 2.0,
    ):
        self.env = env
        self.bounds = bounds
        self.step_size = float(step_size)
        self.search_radius = float(search_radius)
        self.max_iters = int(max_iters)
        self.goal_sample_rate = float(goal_sample_rate)
        self.d_safe = float(d_safe)
        self.obstacle_margin = float(obstacle_margin)
        self.seed = 42

        self.planner: Optional[RRTStar3DPlanner] = None
        self.controllers: Dict[int, PurePursuit3DController] = {}
        self.cached_paths: Dict[int, Optional[List[np.ndarray]]] = {}
        self.planning_times: Dict[int, float] = {}
        self.cached_query_times_ms: Dict[int, float] = {}
        self.replanning_times_ms: Dict[int, float] = {}
        self.replanning_counts: Dict[int, int] = {}
        self.node_expansions: Dict[int, int] = {}
        self.planning_fallbacks: Dict[int, bool] = {}
        self.last_step_replan_ms: float = 0.0
        self._initialized: bool = False
        self._init_signature: Any = None
        self._last_step_seen: int = -1

        if env is not None:
            self.reset()
        else:
            self.planner = RRTStar3DPlanner(
                obstacles=list(obstacles or []),
                bounds=self.bounds,
                step_size=self.step_size,
                search_radius=self.search_radius,
                max_iters=self.max_iters,
                goal_sample_rate=self.goal_sample_rate,
                d_safe=self.d_safe,
                obstacle_margin=self.obstacle_margin,
            )

    def _build_planner(self, margin_override: Optional[float] = None, d_safe_override: Optional[float] = None) -> RRTStar3DPlanner:
        obs_list = (
            list(getattr(self.env, "active_obstacles", self.env.cfg.airspace.obstacles))
            if self.env is not None
            else (self.planner.obstacles if self.planner is not None else [])
        )
        return RRTStar3DPlanner(
            obstacles=obs_list,
            bounds=tuple(self.env.bounds) if self.env is not None else self.bounds,
            step_size=self.step_size,
            search_radius=self.search_radius,
            max_iters=self.max_iters,
            goal_sample_rate=self.goal_sample_rate,
            d_safe=self.env.cfg.physics.d_safe if (self.env is not None and d_safe_override is None) else (self.d_safe if d_safe_override is None else float(d_safe_override)),
            obstacle_margin=self.env.cfg.physics.obstacle_margin if (self.env is not None and margin_override is None) else (self.obstacle_margin if margin_override is None else float(margin_override)),
        )

    def _current_signature(self) -> Any:
        if self.env is None:
            return None
        starts = tuple(tuple(round(float(x), 3) for x in self.env.positions[j]) for j in range(self.env.num_uavs))
        goals = tuple(tuple(round(float(x), 3) for x in self.env.stations[j]) for j in range(self.env.num_uavs))
        obs = tuple(
            tuple(sorted((str(k), str(v)) for k, v in o.items())) if isinstance(o, dict) else tuple(float(x) for x in o)
            for o in getattr(self.env, "active_obstacles", [])
        )
        return (self.env.bounds, starts, goals, obs)

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.seed = int(seed)
        self.controllers = {}
        self.cached_paths = {}
        self.planning_times = {}
        self.cached_query_times_ms = {}
        self.replanning_times_ms = {}
        self.replanning_counts = {}
        self.node_expansions = {}
        self.planning_fallbacks = {}
        self.last_step_replan_ms = 0.0
        self._initialized = False
        self._init_signature = None
        self._last_step_seen = -1
        if self.env is not None:
            self.bounds = tuple(self.env.bounds)
            self.d_safe = float(self.env.cfg.physics.d_safe)
            self.obstacle_margin = float(self.env.cfg.physics.obstacle_margin)
            self.planner = self._build_planner()
            for j in range(self.env.num_uavs):
                self.replanning_counts[j] = 0
                self.replanning_times_ms[j] = 0.0
                self._plan_uav(j, is_initial=True)
            self._initialized = True
            self._init_signature = self._current_signature()
            self._last_step_seen = self.env.current_step

    def _plan_uav(self, j: int, seed_offset: int = 0, is_initial: bool = False) -> float:
        if self.planner is None:
            self.planner = self._build_planner()
        pos = self.env.positions[j]
        goal = self.env.stations[j]
        path, p_time = self.planner.plan_path(pos, goal, seed=self.seed + j + seed_offset)
        exp = int(self.planner.last_expansions)
        used_tight_margin = False
        if path is None:
            tight = self._build_planner(margin_override=self.obstacle_margin, d_safe_override=0.0)
            path, t2 = tight.plan_path(pos, goal, seed=self.seed + j + 100 + seed_offset)
            p_time += t2
            exp += int(tight.last_expansions)
            used_tight_margin = bool(path is not None)

        p_cfg = self.env.cfg.physics
        pl_cfg = self.env.cfg.planner
        self.cached_paths[j] = path
        self.planning_times[j] = self.planning_times.get(j, 0.0) + p_time
        if is_initial:
            self.cached_query_times_ms[j] = float(p_time)
        else:
            self.replanning_times_ms[j] = self.replanning_times_ms.get(j, 0.0) + float(p_time)
        self.node_expansions[j] = self.node_expansions.get(j, 0) + exp
        self.planning_fallbacks[j] = bool(self.planning_fallbacks.get(j, False) or used_tight_margin)
        self.controllers[j] = PurePursuit3DController(
            waypoints=path or [],
            v_max=p_cfg.v_max,
            lookahead_dist=pl_cfg.lookahead_dist,
            acceptance_radius=p_cfg.reach_tolerance,
            decel_dist=pl_cfg.decel_dist,
            a_max=p_cfg.a_max,
        )
        return float(p_time)

    def select_actions(self, obs_dict: Dict[int, np.ndarray]) -> Dict[int, np.ndarray]:
        self.last_step_replan_ms = 0.0
        if (
            not self._initialized
            or self.env.current_step < self._last_step_seen
            or self.planner is None
            or (self.env.current_step == 0 and self._current_signature() != self._init_signature)
        ):
            self.reset(self.seed)
        self._last_step_seen = self.env.current_step

        actions: Dict[int, np.ndarray] = {}
        p_cfg = self.env.cfg.physics
        pl_cfg = self.env.cfg.planner

        for j in range(self.env.num_uavs):
            if j not in self.controllers:
                self.replanning_counts[j] = 0
                self.replanning_times_ms[j] = 0.0
                self._plan_uav(j, is_initial=True)

            pos = self.env.positions[j]
            goal = self.env.stations[j]
            d_final = float(np.linalg.norm(goal - pos))

            if (p_cfg.stop_on_arrival and self.env.arrived_flags.get(j, False)) or d_final <= p_cfg.reach_tolerance:
                actions[j] = np.zeros(3, dtype=np.float32)
                continue

            ctrl = self.controllers[j]
            if len(ctrl.waypoints) >= 2:
                dev_m, _ = compute_path_deviation_and_remaining(pos, ctrl.waypoints, ctrl.active_wp_idx)
                if dev_m > pl_cfg.replan_deviation_threshold or ctrl.consecutive_stalls >= pl_cfg.stall_steps_threshold:
                    self.replanning_counts[j] += 1
                    self.last_step_replan_ms += self._plan_uav(j, seed_offset=self.replanning_counts[j] * 17, is_initial=False)
                    ctrl = self.controllers[j]

            if len(ctrl.waypoints) < 2:
                actions[j] = np.zeros(3, dtype=np.float32)
                continue

            _, cmd_vel, _, _ = ctrl.step(pos, dt=p_cfg.delta_t)
            v_max = max(1e-6, float(p_cfg.v_max))
            actions[j] = np.clip(cmd_vel / v_max, -1.0, 1.0).astype(np.float32)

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
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Single-UAV RRT* diagnostic rollout helper."""
        start = np.asarray(start, dtype=np.float32)
        target = np.asarray(target, dtype=np.float32)
        use_bounds = bounds or self.bounds
        use_obstacles = list(obstacles) if obstacles is not None else (self.planner.obstacles if self.planner else [])

        planner = RRTStar3DPlanner(
            obstacles=use_obstacles,
            bounds=use_bounds,
            step_size=self.step_size,
            search_radius=self.search_radius,
            max_iters=self.max_iters,
            goal_sample_rate=self.goal_sample_rate,
            d_safe=d_safe,
            obstacle_margin=obstacle_margin,
        )
        path_3d, t_plan, exp_nodes = planner.plan_path_with_details(start, target, seed=seed)
        if path_3d is None or len(path_3d) < 2:
            return {
                "status": "NO_PATH_FOUND",
                "planner": "rrt_star",
                "path": [start.tolist()],
                "explored_nodes": [list(p) for p in exp_nodes[:500]],
                "total_path_length": 0.0,
                "planning_time_ms": round(t_plan, 2),
                "min_clearance": round(compute_min_clearance(start, use_obstacles, obstacle_margin), 2),
                "steps_count": 0,
            }

        tracker = PurePursuit3DController(
            waypoints=path_3d,
            v_max=v_max,
            lookahead_dist=10.0,
            acceptance_radius=reach_tolerance,
            decel_dist=15.0,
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
        for _ in range(max_steps):
            if float(np.linalg.norm(curr_pos - target)) <= reach_tolerance:
                status = "GOAL_REACHED"
                break
            next_pos, _, _, _ = tracker.step(curr_pos, dt=delta_t)
            safe_dict, _ = safety.filter_trajectories({0: next_pos}, {0: curr_pos}, enable_filter=True)
            curr_pos = safe_dict[0]
            path_coords.append(curr_pos.tolist())
            if float(np.linalg.norm(curr_pos - target)) <= reach_tolerance:
                status = "GOAL_REACHED"
                break

        p_arr = np.array(path_coords, dtype=np.float32)
        total_len = float(np.sum(np.linalg.norm(np.diff(p_arr, axis=0), axis=1))) if len(p_arr) > 1 else 0.0
        min_overall = min((compute_min_clearance(p, use_obstacles, obstacle_margin) for p in p_arr), default=50.0)
        return {
            "status": status,
            "planner": "rrt_star",
            "path": path_coords,
            "explored_nodes": [list(p) for p in exp_nodes[:500]],
            "total_path_length": round(total_len, 2),
            "planning_time_ms": round(t_plan, 2),
            "min_clearance": round(float(min_overall), 2),
            "steps_count": len(path_coords) - 1,
        }
