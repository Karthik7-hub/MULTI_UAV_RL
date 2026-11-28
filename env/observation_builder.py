"""Unified Navigation-Only Observation & Centralized State Builder.

Implements programmatic observation and global state schemas with:
- Pure 3D navigation features only (zero MEC/offloading dependencies)
- True 3D finite-height obstacle geometry and local sensing radius masking
- Explicit separation between pure RL observations (no planner leakage) and
  HPA*/A*-guided observations (waypoints, path deviation, progress, reference)
- Complete centralized critic fleet state including coarse 3D map occupancy
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from env.geometry import (
    compute_min_obstacle_clearance_3d,
    is_point_valid_3d,
    normalize_obstacles,
    obstacle_surface_distance_and_vector_3d,
    parse_obstacle,
)

NAV_SCHEMA_VERSION: str = "nav_only_v1"


@dataclass(frozen=True)
class NavigationObservationSpec:
    """Programmatic schema deriving actor observation and centralized critic dimensions."""

    num_uavs: int = 4
    has_path_context: bool = False
    num_waypoints_k: int = 3
    max_sensed_obstacles: int = 3
    sensing_radius: float = 25.0
    bounds: Tuple[float, float, float, float, float, float] = (0.0, 200.0, 0.0, 200.0, 0.0, 100.0)
    v_max: float = 15.0
    delta_t: float = 1.0
    d_safe: float = 8.0
    coarse_map_shape: Tuple[int, int, int] = (4, 4, 2)
    schema_version: str = NAV_SCHEMA_VERSION

    def __post_init__(self):
        if self.num_uavs < 1:
            raise ValueError(f"num_uavs must be >= 1, got {self.num_uavs}")

    @property
    def base_obs_dim(self) -> int:
        # pos(3) + vel(3) + goal_rel(3) + goal_dir_unit(3) + near_dist(1) + goal_dist(1)
        # + arrived(1) + time_rem(1) + local_obs(5*M) + local_tangent(2) + local_peers(8*(N-1))
        return 18 + 5 * self.max_sensed_obstacles + 8 * max(0, self.num_uavs - 1)

    @property
    def path_obs_dim(self) -> int:
        if not self.has_path_context:
            return 0
        # waypoints(3*K) + path_dev(1) + path_prog(1) + path_valid(1) + ref_disp(3)
        return 3 * self.num_waypoints_k + 6

    @property
    def obs_dim(self) -> int:
        return self.base_obs_dim + self.path_obs_dim

    @property
    def per_uav_state_dim(self) -> int:
        # pos(3) + vel(3) + goal(3) + goal_rel(3) + goal_dir_unit(3) + near_dist(1)
        # + goal_dist(1) + arrived(1) + collided(1) + min_clear(1) + nearest_obs_vec(3)
        base = 23
        return base + self.path_obs_dim

    @property
    def num_pairs(self) -> int:
        return (self.num_uavs * max(0, self.num_uavs - 1)) // 2

    @property
    def map_encoding_dim(self) -> int:
        gx, gy, gz = self.coarse_map_shape
        return int(gx * gy * gz)

    @property
    def critic_state_dim(self) -> int:
        # per_uav * N + time_rem(1) + pair_dists + pair_risks + coarse_map
        return self.num_uavs * self.per_uav_state_dim + 1 + 2 * self.num_pairs + self.map_encoding_dim

    def to_metadata(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "num_uavs": self.num_uavs,
            "has_path_context": self.has_path_context,
            "num_waypoints_k": self.num_waypoints_k,
            "max_sensed_obstacles": self.max_sensed_obstacles,
            "sensing_radius": float(self.sensing_radius),
            "bounds": list(self.bounds),
            "v_max": float(self.v_max),
            "delta_t": float(self.delta_t),
            "d_safe": float(self.d_safe),
            "coarse_map_shape": list(self.coarse_map_shape),
            "obs_dim": self.obs_dim,
            "critic_state_dim": self.critic_state_dim,
        }


def compute_coarse_obstacle_grid(
    obstacles: Sequence[Any],
    bounds: Tuple[float, float, float, float, float, float],
    grid_shape: Tuple[int, int, int] = (4, 4, 2),
    margin: float = 2.0,
) -> np.ndarray:
    """Computes a fixed-size 3D occupancy density encoding of static obstacles for the centralized critic."""
    nx, ny, nz = grid_shape
    x0, x1, y0, y1, z0, z1 = bounds
    dx = (x1 - x0) / nx
    dy = (y1 - y0) / ny
    dz = (z1 - z0) / nz
    norm_obs = normalize_obstacles(obstacles)
    out = np.zeros((nx, ny, nz), dtype=np.float32)

    if not norm_obs:
        return out.reshape(-1)

    for ix in range(nx):
        cx0 = x0 + (ix + 0.5) * dx
        for iy in range(ny):
            cy0 = y0 + (iy + 0.5) * dy
            for iz in range(nz):
                cz0 = z0 + (iz + 0.5) * dz
                # Sample 2x2x2 sub-points inside the cell to measure volumetric occupancy fraction
                hits = 0
                for sx in (-0.25, 0.25):
                    for sy in (-0.25, 0.25):
                        for sz in (-0.25, 0.25):
                            pt = (cx0 + sx * dx, cy0 + sy * dy, cz0 + sz * dz)
                            if not is_point_valid_3d(pt, norm_obs, bounds=bounds, margin=margin):
                                hits += 1
                out[ix, iy, iz] = hits / 8.0
    return out.reshape(-1)


def compute_obstacle_clearance_tangent(
    pos: np.ndarray,
    goal_pos: np.ndarray,
    obstacles: Sequence[Any],
    max_influence_dist: float = 25.0,
) -> np.ndarray:
    """Computes 2D unit tangent clearance vector around the nearest 3D-relevant obstacle."""
    px = float(pos[0])
    py = float(pos[1])
    pos_z = float(pos[2]) if len(pos) > 2 else 50.0
    sx = float(goal_pos[0])
    sy = float(goal_pos[1])

    min_d_surf = float("inf")
    closest_obs = None
    closest_dxy = 0.0

    for raw_obs in obstacles:
        if isinstance(raw_obs, dict) and raw_obs.get("enabled") is False:
            continue
        obs = parse_obstacle(raw_obs)
        d_3d_surf, _ = obstacle_surface_distance_and_vector_3d(
            np.array([px, py, pos_z], dtype=np.float32), obs, margin=0.0
        )
        if d_3d_surf < min_d_surf:
            min_d_surf = d_3d_surf
            closest_obs = obs
            closest_dxy = math.hypot(px - obs.cx, py - obs.cy)

    if closest_obs is None or min_d_surf > max_influence_dist:
        return np.zeros(2, dtype=np.float32)

    if closest_obs.kind == "cylinder" and (pos_z > (closest_obs.z_max + 5.0) or pos_z < (closest_obs.z_min - 5.0)):
        return np.zeros(2, dtype=np.float32)

    inv_dxy = 1.0 / max(1e-6, closest_dxy)
    rx = (closest_obs.cx - px) * inv_dxy
    ry = (closest_obs.cy - py) * inv_dxy

    gx = sx - px
    gy = sy - py
    d_goal = math.hypot(gx, gy)
    if d_goal < 1e-4:
        return np.zeros(2, dtype=np.float32)
    ugx = gx / d_goal
    ugy = gy / d_goal

    if (ugx * rx + ugy * ry) <= 0.0:
        return np.zeros(2, dtype=np.float32)

    cross = ugx * ry - ugy * rx
    sign = -1.0 if cross >= 0.0 else 1.0
    tx = sign * (-ry)
    ty = sign * rx
    norm = math.hypot(tx, ty)
    if norm > 1e-6:
        return np.array([tx / norm, ty / norm], dtype=np.float32)
    return np.zeros(2, dtype=np.float32)


def compute_path_deviation_and_remaining(
    pos: np.ndarray,
    waypoints: Sequence[np.ndarray],
    active_wp_idx: int = 0,
) -> Tuple[float, float]:
    """Computes minimum 3D distance from pos to planned polyline and remaining distance to goal."""
    if not waypoints or len(waypoints) < 2:
        return 0.0, 0.0

    pos_arr = np.asarray(pos, dtype=np.float32)
    min_dist = float("inf")
    best_seg_idx = 0
    best_proj_pt = np.asarray(waypoints[0], dtype=np.float32)

    for i in range(len(waypoints) - 1):
        a = np.asarray(waypoints[i], dtype=np.float32)
        b = np.asarray(waypoints[i + 1], dtype=np.float32)
        d = b - a
        dd = float(np.dot(d, d))
        t = float(np.clip(np.dot(pos_arr - a, d) / max(dd, 1e-8), 0.0, 1.0))
        proj = a + t * d
        dist = float(np.linalg.norm(pos_arr - proj))
        if dist < min_dist:
            min_dist = dist
            best_seg_idx = i
            best_proj_pt = proj

    rem = float(np.linalg.norm(np.asarray(waypoints[best_seg_idx + 1], dtype=np.float32) - best_proj_pt))
    for i in range(best_seg_idx + 1, len(waypoints) - 1):
        a = np.asarray(waypoints[i], dtype=np.float32)
        b = np.asarray(waypoints[i + 1], dtype=np.float32)
        rem += float(np.linalg.norm(b - a))
    return float(min_dist), float(rem + min_dist)


def build_navigation_uav_obs(
    spec: NavigationObservationSpec,
    uav_id: int,
    positions: Dict[int, np.ndarray],
    velocities: Dict[int, np.ndarray],
    goal_pos: np.ndarray,
    obstacles: Sequence[Any],
    arrived: bool,
    remaining_time_frac: float,
    waypoints: Optional[Sequence[np.ndarray]] = None,
    active_wp_idx: int = 0,
    ref_disp: Optional[np.ndarray] = None,
    path_valid: bool = False,
    peer_alive: Optional[Dict[int, bool]] = None,
) -> np.ndarray:
    """Builds strictly local 3D navigation observation for one UAV."""
    x0, x1, y0, y1, z0, z1 = spec.bounds
    spans = np.array([max(1.0, x1 - x0), max(1.0, y1 - y0), max(1.0, z1 - z0)], dtype=np.float32)
    lo = np.array([x0, y0, z0], dtype=np.float32)
    max_span = float(max(spans))
    max_disp = max(1e-4, spec.v_max * spec.delta_t)

    pos = np.asarray(positions[uav_id], dtype=np.float32)
    vel = np.asarray(velocities[uav_id], dtype=np.float32)
    goal_pos = np.asarray(goal_pos, dtype=np.float32)

    pos_norm = (pos - lo) / spans
    vel_norm = vel / max(1e-4, spec.v_max)
    goal_vec = goal_pos - pos
    d_goal_raw = float(np.linalg.norm(goal_vec))
    goal_rel = goal_vec / max_span
    goal_dir_unit = (goal_vec / d_goal_raw) if d_goal_raw > 1e-4 else np.zeros(3, dtype=np.float32)
    near_dist = np.array([float(min(1.0, d_goal_raw / max(1.0, spec.sensing_radius)))], dtype=np.float32)
    goal_dist = np.array([d_goal_raw / max_span], dtype=np.float32)
    meta_flags = np.array([1.0 if arrived else 0.0, float(np.clip(remaining_time_frac, 0.0, 1.0))], dtype=np.float32)

    # Local 3D obstacles strictly bounded by sensing_radius
    sensed_obs: List[Tuple[float, np.ndarray]] = []
    for raw_obs in obstacles:
        if isinstance(raw_obs, dict) and raw_obs.get("enabled") is False:
            continue
        d_3d, vec_surf = obstacle_surface_distance_and_vector_3d(pos, raw_obs, margin=0.0)
        if d_3d <= spec.sensing_radius:
            sensed_obs.append((d_3d, vec_surf))
    sensed_obs.sort(key=lambda item: item[0])

    obs_feats = []
    for m in range(spec.max_sensed_obstacles):
        if m < len(sensed_obs):
            d_3d, vec_surf = sensed_obs[m]
            v_norm = vec_surf / max(1e-4, spec.sensing_radius)
            d_norm = float(np.clip(d_3d / max(1e-4, spec.sensing_radius), -1.0, 1.0))
            obs_feats.extend([float(v_norm[0]), float(v_norm[1]), float(v_norm[2]), d_norm, 1.0])
        else:
            obs_feats.extend([0.0, 0.0, 0.0, 1.0, 0.0])
    obs_feat_arr = np.array(obs_feats, dtype=np.float32)

    tangent_feat = (
        compute_obstacle_clearance_tangent(pos, goal_pos, obstacles, max_influence_dist=spec.sensing_radius)
        if sensed_obs
        else np.zeros(2, dtype=np.float32)
    )

    # Local peer UAVs strictly masked outside sensing_radius
    peer_feats = []
    for offset in range(1, spec.num_uavs):
        pid = (uav_id + offset) % spec.num_uavs
        alive = True if peer_alive is None else bool(peer_alive.get(pid, True))
        p_peer = np.asarray(positions[pid], dtype=np.float32)
        v_peer = np.asarray(velocities[pid], dtype=np.float32)
        rel_p = p_peer - pos
        d_peer = float(np.linalg.norm(rel_p))
        if alive and d_peer <= spec.sensing_radius:
            rel_p_norm = rel_p / max(1e-4, spec.sensing_radius)
            rel_v_norm = (v_peer - vel) / max(1e-4, spec.v_max)
            risk = float(np.clip((2.0 * spec.d_safe - d_peer) / max(1e-4, 2.0 * spec.d_safe), 0.0, 1.0))
            peer_feats.extend([
                float(rel_p_norm[0]), float(rel_p_norm[1]), float(rel_p_norm[2]),
                float(rel_v_norm[0]), float(rel_v_norm[1]), float(rel_v_norm[2]),
                risk,
                1.0,
            ])
        else:
            peer_feats.extend([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    peer_arr = np.array(peer_feats, dtype=np.float32)

    chunks = [pos_norm, vel_norm, goal_rel, goal_dir_unit, near_dist, goal_dist, meta_flags, obs_feat_arr, tangent_feat, peer_arr]

    if spec.has_path_context:
        wp_offsets = []
        if path_valid and waypoints and len(waypoints) >= 2:
            for k in range(spec.num_waypoints_k):
                w_idx = min(active_wp_idx + k, len(waypoints) - 1)
                wp_k = np.asarray(waypoints[w_idx], dtype=np.float32)
                wp_offsets.append((wp_k - pos) / max_span)
            dev_m, _ = compute_path_deviation_and_remaining(pos, waypoints, active_wp_idx)
            p_dev = dev_m / max_span
            p_prog = float(active_wp_idx) / float(max(1, len(waypoints) - 1))
            pv = 1.0
        else:
            for _ in range(spec.num_waypoints_k):
                wp_offsets.append(np.zeros(3, dtype=np.float32))
            p_dev = 0.0
            p_prog = 0.0
            pv = 0.0

        ref_arr = np.zeros(3, dtype=np.float32) if ref_disp is None else np.asarray(ref_disp, dtype=np.float32)
        chunks.extend([
            np.concatenate(wp_offsets).astype(np.float32),
            np.array([p_dev, p_prog, pv], dtype=np.float32),
            (ref_arr / max_disp).astype(np.float32),
        ])

    obs_vec = np.concatenate(chunks).astype(np.float32)
    assert obs_vec.shape == (spec.obs_dim,), f"Expected obs_dim={spec.obs_dim}, got {obs_vec.shape}"
    return obs_vec


def build_navigation_global_state(
    spec: NavigationObservationSpec,
    positions: Dict[int, np.ndarray],
    velocities: Dict[int, np.ndarray],
    goals: Dict[int, np.ndarray],
    obstacles: Sequence[Any],
    arrived_map: Dict[int, bool],
    collided_map: Dict[int, bool],
    remaining_time_frac: float,
    coarse_map_vec: Optional[np.ndarray] = None,
    waypoints_map: Optional[Dict[int, Sequence[np.ndarray]]] = None,
    active_wp_map: Optional[Dict[int, int]] = None,
    ref_disps: Optional[Dict[int, np.ndarray]] = None,
    path_valid_map: Optional[Dict[int, bool]] = None,
) -> np.ndarray:
    """Builds complete centralized critic fleet state for training-only value estimation."""
    x0, x1, y0, y1, z0, z1 = spec.bounds
    spans = np.array([max(1.0, x1 - x0), max(1.0, y1 - y0), max(1.0, z1 - z0)], dtype=np.float32)
    lo = np.array([x0, y0, z0], dtype=np.float32)
    max_span = float(max(spans))
    max_disp = max(1e-4, spec.v_max * spec.delta_t)
    norm_obs = normalize_obstacles(obstacles)

    parts: List[np.ndarray] = []
    for j in range(spec.num_uavs):
        pos = np.asarray(positions[j], dtype=np.float32)
        vel = np.asarray(velocities[j], dtype=np.float32)
        goal = np.asarray(goals[j], dtype=np.float32)

        pos_norm = (pos - lo) / spans
        vel_norm = vel / max(1e-4, spec.v_max)
        goal_norm = (goal - lo) / spans
        goal_vec = goal - pos
        d_goal_raw = float(np.linalg.norm(goal_vec))
        goal_rel = goal_vec / max_span
        goal_dir_unit = (goal_vec / d_goal_raw) if d_goal_raw > 1e-4 else np.zeros(3, dtype=np.float32)
        near_dist = np.array([float(min(1.0, d_goal_raw / max(1.0, spec.sensing_radius)))], dtype=np.float32)
        goal_dist = np.array([d_goal_raw / max_span], dtype=np.float32)
        flags = np.array(
            [1.0 if arrived_map.get(j, False) else 0.0, 1.0 if collided_map.get(j, False) else 0.0],
            dtype=np.float32,
        )

        # True 3D nearest obstacle vector & clearance for critic
        min_clear = 50.0
        nearest_vec = np.zeros(3, dtype=np.float32)
        for obs in norm_obs:
            d_surf, vec_s = obstacle_surface_distance_and_vector_3d(pos, obs, margin=0.0)
            if d_surf < min_clear:
                min_clear = d_surf
                nearest_vec = vec_s
        obs_summary = np.array(
            [
                float(np.clip(min_clear / 50.0, -1.0, 1.0)),
                float(np.clip(nearest_vec[0] / 50.0, -1.0, 1.0)),
                float(np.clip(nearest_vec[1] / 50.0, -1.0, 1.0)),
                float(np.clip(nearest_vec[2] / 50.0, -1.0, 1.0)),
            ],
            dtype=np.float32,
        )

        parts.extend([pos_norm, vel_norm, goal_norm, goal_rel, goal_dir_unit, near_dist, goal_dist, flags, obs_summary])

        if spec.has_path_context:
            wps = [] if waypoints_map is None else waypoints_map.get(j, [])
            w_idx = 0 if active_wp_map is None else int(active_wp_map.get(j, 0))
            pv = False if path_valid_map is None else bool(path_valid_map.get(j, False))
            ref_d = np.zeros(3, dtype=np.float32) if ref_disps is None else np.asarray(ref_disps.get(j, np.zeros(3)), dtype=np.float32)

            wp_offsets = []
            if pv and wps and len(wps) >= 2:
                for k in range(spec.num_waypoints_k):
                    idx = min(w_idx + k, len(wps) - 1)
                    wp_offsets.append((np.asarray(wps[idx], dtype=np.float32) - pos) / max_span)
                dev_m, _ = compute_path_deviation_and_remaining(pos, wps, w_idx)
                p_dev = dev_m / max_span
                p_prog = float(w_idx) / float(max(1, len(wps) - 1))
                p_flag = 1.0
            else:
                for _ in range(spec.num_waypoints_k):
                    wp_offsets.append(np.zeros(3, dtype=np.float32))
                p_dev = 0.0
                p_prog = 0.0
                p_flag = 0.0

            parts.extend([
                np.concatenate(wp_offsets).astype(np.float32),
                np.array([p_dev, p_prog, p_flag], dtype=np.float32),
                (ref_d / max_disp).astype(np.float32),
            ])

    # Global time, pairwise separations, and coarse 3D map occupancy
    parts.append(np.array([float(np.clip(remaining_time_frac, 0.0, 1.0))], dtype=np.float32))

    if spec.num_pairs > 0:
        pair_dists = []
        pair_risks = []
        for a in range(spec.num_uavs):
            for b in range(a + 1, spec.num_uavs):
                d_ab = float(np.linalg.norm(np.asarray(positions[a]) - np.asarray(positions[b])))
                pair_dists.append(d_ab / max_span)
                pair_risks.append(float(np.clip((2.0 * spec.d_safe - d_ab) / max(1e-4, 2.0 * spec.d_safe), 0.0, 1.0)))
        parts.append(np.array(pair_dists, dtype=np.float32))
        parts.append(np.array(pair_risks, dtype=np.float32))

    if coarse_map_vec is None:
        coarse_map_vec = compute_coarse_obstacle_grid(obstacles, spec.bounds, spec.coarse_map_shape)
    parts.append(np.asarray(coarse_map_vec, dtype=np.float32))

    state = np.concatenate(parts).astype(np.float32)
    assert state.shape == (spec.critic_state_dim,), (
        f"Expected critic_state_dim={spec.critic_state_dim}, got {state.shape}"
    )
    return state
