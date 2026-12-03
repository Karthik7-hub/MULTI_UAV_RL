"""Unified Navigation-Only Observation & Centralized State Builder.

Implements programmatic observation and global state schemas with:
- Pure 3D navigation features only (zero MEC/offloading dependencies)
- True 3D finite-height obstacle geometry and local sensing radius masking
- Explicit separation between pure RL observations (no planner leakage) and
  HPA*/A*-guided observations (waypoints, path deviation, progress, reference)
- Complete centralized critic fleet state including cached coarse 3D map occupancy
- Precomputed path polyline metadata and per-step geometry cache reuse (zero duplicate scans)
"""

from collections import OrderedDict
from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

from env.geometry import (
    NormalizedObstacle,
    ObstacleTable,
    compile_obstacle_table,
    is_point_valid_3d,
    nearest_and_sensed_obstacles_3d,
    obstacle_surface_distance_and_vector_3d,
    parse_obstacle,
)

NAV_SCHEMA_VERSION: str = "nav_only_v1"

_COARSE_MAP_CACHE: "OrderedDict[Tuple[Any, ...], np.ndarray]" = OrderedDict()
_MAX_COARSE_CACHE = 256


@dataclass(frozen=True)
class NavigationObservationSpec:
    """Programmatic schema deriving actor observation and centralized critic dimensions."""

    num_uavs: int = 4
    has_path_context: bool = False
    num_waypoints_k: int = 3
    max_sensed_obstacles: int = 3
    sensing_radius: float = 25.0
    bounds: Tuple[float, float, float, float, float, float] = (0.0, 200.0, 0.0, 200.0, 0.0, 100.0)
    v_max: float = 5.0
    delta_t: float = 0.5
    d_safe: float = 5.0
    coarse_map_shape: Tuple[int, int, int] = (4, 4, 2)
    schema_version: str = NAV_SCHEMA_VERSION

    def __post_init__(self):
        if self.num_uavs < 1:
            raise ValueError(f"num_uavs must be >= 1, got {self.num_uavs}")

    @property
    def base_obs_dim(self) -> int:
        return 18 + 5 * self.max_sensed_obstacles + 8 * max(0, self.num_uavs - 1)

    @property
    def path_obs_dim(self) -> int:
        if not self.has_path_context:
            return 0
        return 3 * self.num_waypoints_k + 6

    @property
    def obs_dim(self) -> int:
        return self.base_obs_dim + self.path_obs_dim

    @property
    def per_uav_state_dim(self) -> int:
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


class PrecomputedPolyline:
    """Stores precomputed segment deltas and cumulative remaining lengths for O(1) remaining lookup."""

    def __init__(self, waypoints: Sequence[np.ndarray]):
        pts = [np.asarray(w, dtype=np.float32) for w in waypoints]
        self.num_pts = len(pts)
        self.pts = pts
        n_seg = max(0, self.num_pts - 1)
        self.ax = np.zeros(n_seg, dtype=np.float32)
        self.ay = np.zeros(n_seg, dtype=np.float32)
        self.az = np.zeros(n_seg, dtype=np.float32)
        self.dx = np.zeros(n_seg, dtype=np.float32)
        self.dy = np.zeros(n_seg, dtype=np.float32)
        self.dz = np.zeros(n_seg, dtype=np.float32)
        self.seg_len = np.zeros(n_seg, dtype=np.float32)
        self.seg_len_sq = np.zeros(n_seg, dtype=np.float32)
        self.rem_from_vertex = np.zeros(self.num_pts, dtype=np.float32)

        for i in range(n_seg):
            a = pts[i]
            b = pts[i + 1]
            self.ax[i], self.ay[i], self.az[i] = float(a[0]), float(a[1]), float(a[2])
            vx, vy, vz = float(b[0] - a[0]), float(b[1] - a[1]), float(b[2] - a[2])
            self.dx[i], self.dy[i], self.dz[i] = vx, vy, vz
            l2 = vx * vx + vy * vy + vz * vz
            self.seg_len_sq[i] = l2
            self.seg_len[i] = math.sqrt(l2)

        acc = 0.0
        for i in range(n_seg - 1, -1, -1):
            acc += float(self.seg_len[i])
            self.rem_from_vertex[i] = acc

    def deviation_and_remaining(self, pos: Any, active_wp_idx: int = 0) -> Tuple[float, float]:
        if self.num_pts < 2:
            return 0.0, 0.0
        px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
        min_d2 = float("inf")
        best_seg = 0
        best_t = 0.0
        n_seg = self.num_pts - 1

        ax, ay, az = self.ax, self.ay, self.az
        dx, dy, dz = self.dx, self.dy, self.dz
        l2_arr = self.seg_len_sq

        for i in range(n_seg):
            l2 = float(l2_arr[i])
            if l2 < 1e-12:
                rx = px - float(ax[i])
                ry = py - float(ay[i])
                rz = pz - float(az[i])
                d2 = rx * rx + ry * ry + rz * rz
                t = 0.0
            else:
                t = ((px - float(ax[i])) * float(dx[i]) + (py - float(ay[i])) * float(dy[i]) + (pz - float(az[i])) * float(dz[i])) / l2
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                rx = px - (float(ax[i]) + t * float(dx[i]))
                ry = py - (float(ay[i]) + t * float(dy[i]))
                rz = pz - (float(az[i]) + t * float(dz[i]))
                d2 = rx * rx + ry * ry + rz * rz
            if d2 < min_d2:
                min_d2 = d2
                best_seg = i
                best_t = t

        start_seg = max(int(active_wp_idx) - 1, best_seg)
        rem = (1.0 - best_t) * float(self.seg_len[start_seg]) if start_seg < n_seg else 0.0
        if start_seg + 1 < self.num_pts:
            rem += float(self.rem_from_vertex[start_seg + 1])
        return math.sqrt(min_d2), float(rem)


def compute_coarse_obstacle_grid(
    obstacles: Union[Sequence[Any], ObstacleTable],
    bounds: Tuple[float, float, float, float, float, float],
    grid_shape: Tuple[int, int, int] = (4, 4, 2),
    margin: float = 2.0,
) -> np.ndarray:
    """Computes/caches a fixed-size 3D occupancy density encoding of static obstacles."""
    obs_table = compile_obstacle_table(obstacles)
    key = (tuple(float(v) for v in bounds), tuple(int(v) for v in grid_shape), round(float(margin), 6), obs_table.obstacles)
    cached = _COARSE_MAP_CACHE.get(key)
    if cached is not None:
        _COARSE_MAP_CACHE.move_to_end(key)
        return cached

    nx, ny, nz = grid_shape
    x0, x1, y0, y1, z0, z1 = bounds
    dx = (x1 - x0) / nx
    dy = (y1 - y0) / ny
    dz = (z1 - z0) / nz
    out = np.zeros((nx, ny, nz), dtype=np.float32)

    if obs_table.count > 0:
        for ix in range(nx):
            cx0 = x0 + (ix + 0.5) * dx
            for iy in range(ny):
                cy0 = y0 + (iy + 0.5) * dy
                for iz in range(nz):
                    cz0 = z0 + (iz + 0.5) * dz
                    hits = 0
                    for sx in (-0.25, 0.25):
                        for sy in (-0.25, 0.25):
                            for sz in (-0.25, 0.25):
                                pt = (cx0 + sx * dx, cy0 + sy * dy, cz0 + sz * dz)
                                if not is_point_valid_3d(pt, obs_table, bounds=bounds, margin=margin):
                                    hits += 1
                    out[ix, iy, iz] = hits / 8.0

    flat = out.reshape(-1)
    _COARSE_MAP_CACHE[key] = flat
    if len(_COARSE_MAP_CACHE) > _MAX_COARSE_CACHE:
        _COARSE_MAP_CACHE.popitem(last=False)
    return flat


def _tangent_from_closest_obs(
    px: float,
    py: float,
    pz: float,
    gx: float,
    gy: float,
    closest_obs: NormalizedObstacle,
) -> Tuple[float, float]:
    """Computes exact 2D unit tangent clearance vector given nearest obstacle."""
    if closest_obs.kind == "cylinder" and (pz > (closest_obs.z_max + 5.0) or pz < (closest_obs.z_min - 5.0)):
        return 0.0, 0.0

    dx_o = px - closest_obs.cx
    dy_o = py - closest_obs.cy
    inv_dxy = 1.0 / max(1e-6, math.hypot(dx_o, dy_o))
    rx = -dx_o * inv_dxy
    ry = -dy_o * inv_dxy

    gvx = gx - px
    gvy = gy - py
    d_goal = math.hypot(gvx, gvy)
    if d_goal < 1e-4:
        return 0.0, 0.0
    ugx = gvx / d_goal
    ugy = gvy / d_goal

    if (ugx * rx + ugy * ry) <= 0.0:
        return 0.0, 0.0

    cross = ugx * ry - ugy * rx
    sign = -1.0 if cross >= 0.0 else 1.0
    tx = sign * (-ry)
    ty = sign * rx
    norm = math.hypot(tx, ty)
    if norm > 1e-6:
        return tx / norm, ty / norm
    return 0.0, 0.0


def compute_obstacle_clearance_tangent(
    pos: np.ndarray,
    goal_pos: np.ndarray,
    obstacles: Union[Sequence[Any], ObstacleTable],
    max_influence_dist: float = 25.0,
) -> np.ndarray:
    """Computes 2D unit tangent clearance vector around the nearest 3D-relevant obstacle."""
    px = float(pos[0])
    py = float(pos[1])
    pos_z = float(pos[2]) if len(pos) > 2 else 50.0
    sx = float(goal_pos[0])
    sy = float(goal_pos[1])

    obs_seq = obstacles.obstacles if isinstance(obstacles, ObstacleTable) else obstacles
    min_d_surf = float("inf")
    closest_obs: Optional[NormalizedObstacle] = None

    for raw_obs in obs_seq:
        if isinstance(raw_obs, NormalizedObstacle):
            obs = raw_obs
        else:
            if isinstance(raw_obs, dict) and raw_obs.get("enabled") is False:
                continue
            obs = parse_obstacle(raw_obs)
        d_3d_surf, _ = obstacle_surface_distance_and_vector_3d(
            np.array([px, py, pos_z], dtype=np.float32), obs, margin=0.0
        )
        if d_3d_surf < min_d_surf:
            min_d_surf = d_3d_surf
            closest_obs = obs

    if closest_obs is None or min_d_surf > max_influence_dist:
        return np.zeros(2, dtype=np.float32)

    tx, ty = _tangent_from_closest_obs(px, py, pos_z, sx, sy, closest_obs)
    return np.array([tx, ty], dtype=np.float32)


def compute_path_deviation_and_remaining(
    pos: np.ndarray,
    waypoints: Sequence[np.ndarray],
    active_wp_idx: int = 0,
    polyline: Optional[PrecomputedPolyline] = None,
) -> Tuple[float, float]:
    """Computes minimum 3D distance from pos to planned polyline and remaining distance to goal."""
    if polyline is not None:
        return polyline.deviation_and_remaining(pos, active_wp_idx)
    if not waypoints or len(waypoints) < 2:
        return 0.0, 0.0

    px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
    min_dist_sq = float("inf")
    best_seg_idx = 0
    best_proj = 0.0
    n_pts = len(waypoints)

    for i in range(n_pts - 1):
        a = waypoints[i]
        b = waypoints[i + 1]
        ax, ay, az = float(a[0]), float(a[1]), float(a[2])
        dx = float(b[0]) - ax
        dy = float(b[1]) - ay
        dz = float(b[2]) - az
        seg_len_sq = dx * dx + dy * dy + dz * dz
        if seg_len_sq < 1e-12:
            rx, ry, rz = px - ax, py - ay, pz - az
            d2 = rx * rx + ry * ry + rz * rz
            t = 0.0
        else:
            t = ((px - ax) * dx + (py - ay) * dy + (pz - az) * dz) / seg_len_sq
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
            rx = px - (ax + t * dx)
            ry = py - (ay + t * dy)
            rz = pz - (az + t * dz)
            d2 = rx * rx + ry * ry + rz * rz
        if d2 < min_dist_sq:
            min_dist_sq = d2
            best_seg_idx = i
            best_proj = t

    start_seg = max(active_wp_idx - 1, best_seg_idx)
    remaining = 0.0
    if start_seg < n_pts - 1:
        a = waypoints[start_seg]
        b = waypoints[start_seg + 1]
        remaining += (1.0 - best_proj) * math.sqrt(
            (float(b[0]) - float(a[0])) ** 2 + (float(b[1]) - float(a[1])) ** 2 + (float(b[2]) - float(a[2])) ** 2
        )
        for k in range(start_seg + 1, n_pts - 1):
            p1, p2 = waypoints[k], waypoints[k + 1]
            remaining += math.sqrt(
                (float(p2[0]) - float(p1[0])) ** 2 + (float(p2[1]) - float(p1[1])) ** 2 + (float(p2[2]) - float(p1[2])) ** 2
            )

    return math.sqrt(min_dist_sq), float(remaining)


def build_agent_navigation_observation(
    spec: NavigationObservationSpec,
    uav_id: int,
    positions: Dict[int, np.ndarray],
    velocities: Dict[int, np.ndarray],
    goal_pos: np.ndarray,
    obstacles: Union[Sequence[Any], ObstacleTable],
    arrived: bool,
    remaining_time_frac: float,
    waypoints: Optional[Sequence[np.ndarray]] = None,
    active_wp_idx: int = 0,
    ref_disp: Optional[np.ndarray] = None,
    path_valid: bool = False,
    peer_alive: Optional[Dict[int, bool]] = None,
    precomputed_obs_scan: Optional[Tuple[float, float, float, float, List[Tuple[float, float, float, float, NormalizedObstacle]]]] = None,
    precomputed_path_dev: Optional[float] = None,
) -> np.ndarray:
    """Builds strictly local 3D navigation observation for one UAV."""
    x0, x1, y0, y1, z0, z1 = spec.bounds
    sx = max(1.0, x1 - x0)
    sy = max(1.0, y1 - y0)
    sz = max(1.0, z1 - z0)
    max_span = max(sx, sy, sz)
    inv_span = 1.0 / max_span
    inv_sens = 1.0 / max(1e-4, spec.sensing_radius)
    inv_vmax = 1.0 / max(1e-4, spec.v_max)
    inv_disp = 1.0 / max(1e-4, spec.v_max * spec.delta_t)
    inv_near = 1.0 / max(1.0, spec.sensing_radius)

    pos = np.asarray(positions[uav_id], dtype=np.float32)
    vel = np.asarray(velocities[uav_id], dtype=np.float32)
    gpos = np.asarray(goal_pos, dtype=np.float32)
    px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
    vx, vy, vz = float(vel[0]), float(vel[1]), float(vel[2])
    gx, gy, gz = float(gpos[0]), float(gpos[1]), float(gpos[2])

    gvx, gvy, gvz = gx - px, gy - py, gz - pz
    d_goal_raw = math.sqrt(gvx * gvx + gvy * gvy + gvz * gvz)
    if d_goal_raw > 1e-4:
        ugx, ugy, ugz = gvx / d_goal_raw, gvy / d_goal_raw, gvz / d_goal_raw
    else:
        ugx = ugy = ugz = 0.0

    # Single-pass local & global obstacle scan
    if precomputed_obs_scan is not None:
        _, _, _, _, sensed_obs = precomputed_obs_scan
    else:
        _, _, _, _, sensed_obs = nearest_and_sensed_obstacles_3d(
            pos, obstacles, sensing_radius=spec.sensing_radius, margin=0.0
        )

    out = np.empty(spec.obs_dim, dtype=np.float32)
    # Header: 16 floats
    out[0] = (px - x0) / sx
    out[1] = (py - y0) / sy
    out[2] = (pz - z0) / sz
    out[3] = vx * inv_vmax
    out[4] = vy * inv_vmax
    out[5] = vz * inv_vmax
    out[6] = gvx * inv_span
    out[7] = gvy * inv_span
    out[8] = gvz * inv_span
    out[9] = ugx
    out[10] = ugy
    out[11] = ugz
    nd_val = d_goal_raw * inv_near
    out[12] = 1.0 if nd_val > 1.0 else nd_val
    out[13] = d_goal_raw * inv_span
    out[14] = 1.0 if arrived else 0.0
    out[15] = 0.0 if remaining_time_frac < 0.0 else (1.0 if remaining_time_frac > 1.0 else float(remaining_time_frac))

    # Local 3D obstacles strictly masked outside sensing_radius [16 : 16 + 5*M]
    ptr = 16
    n_sensed = len(sensed_obs)
    for m in range(spec.max_sensed_obstacles):
        if m < n_sensed:
            d_3d, ox, oy, oz, _ = sensed_obs[m]
            dn = d_3d * inv_sens
            if dn < -1.0:
                dn = -1.0
            elif dn > 1.0:
                dn = 1.0
            out[ptr] = ox * inv_sens
            out[ptr + 1] = oy * inv_sens
            out[ptr + 2] = oz * inv_sens
            out[ptr + 3] = dn
            out[ptr + 4] = 1.0
        else:
            out[ptr] = 0.0
            out[ptr + 1] = 0.0
            out[ptr + 2] = 0.0
            out[ptr + 3] = 1.0
            out[ptr + 4] = 0.0
        ptr += 5

    # Local obstacle tangent [ptr : ptr + 2] reused directly from nearest sensed obstacle
    if n_sensed > 0:
        tx, ty = _tangent_from_closest_obs(px, py, pz, gx, gy, sensed_obs[0][4])
        out[ptr] = tx
        out[ptr + 1] = ty
    else:
        out[ptr] = 0.0
        out[ptr + 1] = 0.0
    ptr += 2

    # Local peer UAVs strictly masked outside sensing_radius [ptr : ptr + 8*(N-1)]
    sens_r = spec.sensing_radius
    inv_2dsafe = 1.0 / max(1e-4, 2.0 * spec.d_safe)
    two_dsafe = 2.0 * spec.d_safe
    for offset in range(1, spec.num_uavs):
        pid = (uav_id + offset) % spec.num_uavs
        alive = True if peer_alive is None else bool(peer_alive.get(pid, True))
        if alive:
            pp = positions[pid]
            rpx = float(pp[0]) - px
            rpy = float(pp[1]) - py
            rpz = float(pp[2]) - pz
            d_peer = math.sqrt(rpx * rpx + rpy * rpy + rpz * rpz)
            if d_peer <= sens_r:
                vp = velocities[pid]
                risk = (two_dsafe - d_peer) * inv_2dsafe
                if risk < 0.0:
                    risk = 0.0
                elif risk > 1.0:
                    risk = 1.0
                out[ptr] = rpx * inv_sens
                out[ptr + 1] = rpy * inv_sens
                out[ptr + 2] = rpz * inv_sens
                out[ptr + 3] = (float(vp[0]) - vx) * inv_vmax
                out[ptr + 4] = (float(vp[1]) - vy) * inv_vmax
                out[ptr + 5] = (float(vp[2]) - vz) * inv_vmax
                out[ptr + 6] = risk
                out[ptr + 7] = 1.0
            else:
                out[ptr : ptr + 8] = 0.0
        else:
            out[ptr : ptr + 8] = 0.0
        ptr += 8

    # Optional hierarchical path guidance context
    if spec.has_path_context:
        has_wps = bool(path_valid and waypoints and len(waypoints) >= 2)
        if has_wps:
            last_w = len(waypoints) - 1
            for k in range(spec.num_waypoints_k):
                w_idx = min(active_wp_idx + k, last_w)
                wp = waypoints[w_idx]
                out[ptr] = (float(wp[0]) - px) * inv_span
                out[ptr + 1] = (float(wp[1]) - py) * inv_span
                out[ptr + 2] = (float(wp[2]) - pz) * inv_span
                ptr += 3
            if precomputed_path_dev is not None:
                dev_m = float(precomputed_path_dev)
            else:
                dev_m, _ = compute_path_deviation_and_remaining(pos, waypoints, active_wp_idx)
            out[ptr] = dev_m * inv_span
            out[ptr + 1] = float(active_wp_idx) / float(max(1, last_w))
            out[ptr + 2] = 1.0
            ptr += 3
        else:
            block_len = 3 * spec.num_waypoints_k + 3
            out[ptr : ptr + block_len] = 0.0
            ptr += block_len

        if ref_disp is not None:
            out[ptr] = float(ref_disp[0]) * inv_disp
            out[ptr + 1] = float(ref_disp[1]) * inv_disp
            out[ptr + 2] = float(ref_disp[2]) * inv_disp
        else:
            out[ptr : ptr + 3] = 0.0
        ptr += 3

    return out


def build_navigation_global_state(
    spec: NavigationObservationSpec,
    positions: Dict[int, np.ndarray],
    velocities: Dict[int, np.ndarray],
    goals: Dict[int, np.ndarray],
    obstacles: Union[Sequence[Any], ObstacleTable],
    arrived_map: Dict[int, bool],
    collided_map: Dict[int, bool],
    remaining_time_frac: float,
    coarse_map_vec: Optional[np.ndarray] = None,
    waypoints_map: Optional[Dict[int, Sequence[np.ndarray]]] = None,
    active_wp_map: Optional[Dict[int, int]] = None,
    ref_disps: Optional[Dict[int, np.ndarray]] = None,
    path_valid_map: Optional[Dict[int, bool]] = None,
    precomputed_obs_scans: Optional[Dict[int, Tuple[float, float, float, float, Any]]] = None,
    precomputed_path_devs: Optional[Dict[int, float]] = None,
) -> np.ndarray:
    """Builds complete centralized critic fleet state for training-only value estimation."""
    x0, x1, y0, y1, z0, z1 = spec.bounds
    sx = max(1.0, x1 - x0)
    sy = max(1.0, y1 - y0)
    sz = max(1.0, z1 - z0)
    max_span = max(sx, sy, sz)
    inv_span = 1.0 / max_span
    inv_vmax = 1.0 / max(1e-4, spec.v_max)
    inv_disp = 1.0 / max(1e-4, spec.v_max * spec.delta_t)
    inv_near = 1.0 / max(1.0, spec.sensing_radius)

    obs_table = compile_obstacle_table(obstacles) if precomputed_obs_scans is None else None
    out = np.empty(spec.critic_state_dim, dtype=np.float32)
    ptr = 0

    for j in range(spec.num_uavs):
        p = positions[j]
        v = velocities[j]
        g = goals[j]
        px, py, pz = float(p[0]), float(p[1]), float(p[2])
        gx, gy, gz = float(g[0]), float(g[1]), float(g[2])
        gvx, gvy, gvz = gx - px, gy - py, gz - pz
        d_goal_raw = math.sqrt(gvx * gvx + gvy * gvy + gvz * gvz)
        if d_goal_raw > 1e-4:
            ugx, ugy, ugz = gvx / d_goal_raw, gvy / d_goal_raw, gvz / d_goal_raw
        else:
            ugx = ugy = ugz = 0.0

        out[ptr] = (px - x0) / sx
        out[ptr + 1] = (py - y0) / sy
        out[ptr + 2] = (pz - z0) / sz
        out[ptr + 3] = float(v[0]) * inv_vmax
        out[ptr + 4] = float(v[1]) * inv_vmax
        out[ptr + 5] = float(v[2]) * inv_vmax
        out[ptr + 6] = (gx - x0) / sx
        out[ptr + 7] = (gy - y0) / sy
        out[ptr + 8] = (gz - z0) / sz
        out[ptr + 9] = gvx * inv_span
        out[ptr + 10] = gvy * inv_span
        out[ptr + 11] = gvz * inv_span
        out[ptr + 12] = ugx
        out[ptr + 13] = ugy
        out[ptr + 14] = ugz
        nd = d_goal_raw * inv_near
        out[ptr + 15] = 1.0 if nd > 1.0 else nd
        out[ptr + 16] = d_goal_raw * inv_span
        out[ptr + 17] = 1.0 if arrived_map.get(j, False) else 0.0
        out[ptr + 18] = 1.0 if collided_map.get(j, False) else 0.0
        ptr += 19

        if precomputed_obs_scans is not None and j in precomputed_obs_scans:
            min_clear, nvx, nvy, nvz, _ = precomputed_obs_scans[j]
        else:
            min_clear, nvx, nvy, nvz, _ = nearest_and_sensed_obstacles_3d(
                p, obs_table, sensing_radius=0.0, margin=0.0
            )
        mc_n = max(-1.0, min(1.0, min_clear * 0.02))
        nx_n = max(-1.0, min(1.0, nvx * 0.02))
        ny_n = max(-1.0, min(1.0, nvy * 0.02))
        nz_n = max(-1.0, min(1.0, nvz * 0.02))
        out[ptr] = mc_n
        out[ptr + 1] = nx_n
        out[ptr + 2] = ny_n
        out[ptr + 3] = nz_n
        ptr += 4

        if spec.has_path_context:
            wps = () if waypoints_map is None else waypoints_map.get(j, ())
            w_idx = 0 if active_wp_map is None else int(active_wp_map.get(j, 0))
            pv = False if path_valid_map is None else bool(path_valid_map.get(j, False))
            if pv and wps and len(wps) >= 2:
                last_w = len(wps) - 1
                for k in range(spec.num_waypoints_k):
                    idx = min(w_idx + k, last_w)
                    wp = wps[idx]
                    out[ptr] = (float(wp[0]) - px) * inv_span
                    out[ptr + 1] = (float(wp[1]) - py) * inv_span
                    out[ptr + 2] = (float(wp[2]) - pz) * inv_span
                    ptr += 3
                if precomputed_path_devs is not None and j in precomputed_path_devs:
                    dev_m = float(precomputed_path_devs[j])
                else:
                    dev_m, _ = compute_path_deviation_and_remaining(p, wps, w_idx)
                out[ptr] = dev_m * inv_span
                out[ptr + 1] = float(w_idx) / float(max(1, last_w))
                out[ptr + 2] = 1.0
                ptr += 3
            else:
                block_len = 3 * spec.num_waypoints_k + 3
                out[ptr : ptr + block_len] = 0.0
                ptr += block_len

            ref_d = None if ref_disps is None else ref_disps.get(j)
            if ref_d is not None:
                out[ptr] = float(ref_d[0]) * inv_disp
                out[ptr + 1] = float(ref_d[1]) * inv_disp
                out[ptr + 2] = float(ref_d[2]) * inv_disp
            else:
                out[ptr : ptr + 3] = 0.0
            ptr += 3

    out[ptr] = 0.0 if remaining_time_frac < 0.0 else (1.0 if remaining_time_frac > 1.0 else float(remaining_time_frac))
    ptr += 1

    if spec.num_pairs > 0:
        inv_2dsafe = 1.0 / max(1e-4, 2.0 * spec.d_safe)
        two_dsafe = 2.0 * spec.d_safe
        risk_ptr = ptr + spec.num_pairs
        dist_ptr = ptr
        for a in range(spec.num_uavs):
            pa = positions[a]
            ax, ay, az = float(pa[0]), float(pa[1]), float(pa[2])
            for b in range(a + 1, spec.num_uavs):
                pb = positions[b]
                dx = ax - float(pb[0])
                dy = ay - float(pb[1])
                dz = az - float(pb[2])
                d_ab = math.sqrt(dx * dx + dy * dy + dz * dz)
                out[dist_ptr] = d_ab * inv_span
                risk = (two_dsafe - d_ab) * inv_2dsafe
                out[risk_ptr] = 0.0 if risk < 0.0 else (1.0 if risk > 1.0 else risk)
                dist_ptr += 1
                risk_ptr += 1
        ptr = risk_ptr

    if coarse_map_vec is None:
        coarse_map_vec = compute_coarse_obstacle_grid(obstacles, spec.bounds, spec.coarse_map_shape, margin=2.0)
    cm_len = spec.map_encoding_dim
    out[ptr : ptr + cm_len] = coarse_map_vec
    return out


# Backward-compatible aliases
build_navigation_uav_obs = build_agent_navigation_observation
