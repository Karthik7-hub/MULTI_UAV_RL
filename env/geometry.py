"""Shared 3D obstacle geometry, exact continuous intersection, and signed distance utilities.

Supports finite-height cylinders and 3D spheres uniformly across planners,
safety filters, observation builders, environments, and the simulator.
Includes precompiled immutable `ObstacleTable` buffers so static maps are
parsed once per layout rather than inside per-step training hot loops.
"""

from collections import OrderedDict
from dataclasses import dataclass
import math
from typing import Any, List, Optional, Sequence, Tuple, Union
import numpy as np


@dataclass(frozen=True)
class NormalizedObstacle:
    """Canonical representation of a 3D cylindrical or spherical obstacle."""

    kind: str  # "cylinder" or "sphere"
    cx: float
    cy: float
    cz: float
    radius: float
    z_min: float
    z_max: float


class ObstacleTable:
    """Precompiled static obstacle storage for zero-allocation hot-path queries."""

    def __init__(self, norm_obstacles: Tuple[NormalizedObstacle, ...]):
        self.obstacles: Tuple[NormalizedObstacle, ...] = norm_obstacles
        self.count: int = len(norm_obstacles)
        if self.count == 0:
            empty_f = np.zeros(0, dtype=np.float32)
            self.cx = empty_f
            self.cy = empty_f
            self.cz = empty_f
            self.radius = empty_f
            self.z_min = empty_f
            self.z_max = empty_f
            self.is_sphere = np.zeros(0, dtype=bool)
        else:
            self.cx = np.array([o.cx for o in norm_obstacles], dtype=np.float32)
            self.cy = np.array([o.cy for o in norm_obstacles], dtype=np.float32)
            self.cz = np.array([o.cz for o in norm_obstacles], dtype=np.float32)
            self.radius = np.array([o.radius for o in norm_obstacles], dtype=np.float32)
            self.z_min = np.array([o.z_min for o in norm_obstacles], dtype=np.float32)
            self.z_max = np.array([o.z_max for o in norm_obstacles], dtype=np.float32)
            self.is_sphere = np.array([o.kind == "sphere" for o in norm_obstacles], dtype=bool)


_OBSTACLE_TABLE_CACHE: "OrderedDict[Tuple[NormalizedObstacle, ...], ObstacleTable]" = OrderedDict()
_MAX_TABLE_CACHE = 256


def parse_obstacle(obs: Any) -> NormalizedObstacle:
    """Normalizes tuple or dict obstacle specifications into NormalizedObstacle."""
    if isinstance(obs, NormalizedObstacle):
        return obs
    if isinstance(obs, dict):
        kind = str(obs.get("type", "cylinder")).lower()
        if kind == "sphere":
            cx = float(obs["cx"])
            cy = float(obs["cy"])
            cz = float(obs.get("cz", 40.0))
            r = float(obs["radius"])
            return NormalizedObstacle("sphere", cx, cy, cz, r, cz - r, cz + r)
        cx = float(obs["cx"])
        cy = float(obs["cy"])
        r = float(obs["radius"])
        h = float(obs.get("height", obs.get("z_max", 80.0)))
        z_min = float(obs.get("z_min", 0.0))
        z_max = float(obs.get("z_max", h))
        return NormalizedObstacle("cylinder", cx, cy, 0.5 * (z_min + z_max), r, z_min, z_max)

    if isinstance(obs, (list, tuple)) and len(obs) >= 5 and isinstance(obs[0], str):
        kind = str(obs[0]).lower()
        if kind == "sphere":
            cx, cy, cz, r = float(obs[1]), float(obs[2]), float(obs[3]), float(obs[4])
            return NormalizedObstacle("sphere", cx, cy, cz, r, cz - r, cz + r)
        cx, cy, r, h = float(obs[1]), float(obs[2]), float(obs[3]), float(obs[4])
        z_min = float(obs[5]) if len(obs) >= 6 else 0.0
        z_max = float(obs[6]) if len(obs) >= 7 else h
        return NormalizedObstacle("cylinder", cx, cy, 0.5 * (z_min + z_max), r, z_min, z_max)

    if len(obs) == 5:
        if isinstance(obs[4], str):
            kind = str(obs[4]).lower()
            if kind == "sphere":
                cx, cy, cz, r = float(obs[0]), float(obs[1]), float(obs[2]), float(obs[3])
                return NormalizedObstacle("sphere", cx, cy, cz, r, cz - r, cz + r)
            cx, cy, r, h = float(obs[0]), float(obs[1]), float(obs[2]), float(obs[3])
            return NormalizedObstacle("cylinder", cx, cy, 0.5 * h, r, 0.0, h)
        cx, cy, r, z_min, z_max = float(obs[0]), float(obs[1]), float(obs[2]), float(obs[3]), float(obs[4])
        return NormalizedObstacle("cylinder", cx, cy, 0.5 * (z_min + z_max), r, z_min, z_max)

    cx, cy, r, h = float(obs[0]), float(obs[1]), float(obs[2]), float(obs[3])
    return NormalizedObstacle("cylinder", cx, cy, 0.5 * h, r, 0.0, h)


def normalize_obstacles(obstacles: Union[Sequence[Any], ObstacleTable]) -> Tuple[NormalizedObstacle, ...]:
    """Converts a sequence of obstacles (ignoring disabled dict entries) to canonical tuples."""
    if isinstance(obstacles, ObstacleTable):
        return obstacles.obstacles
    if isinstance(obstacles, tuple) and (not obstacles or isinstance(obstacles[0], NormalizedObstacle)):
        return obstacles
    out: List[NormalizedObstacle] = []
    for obs in obstacles:
        if isinstance(obs, dict) and obs.get("enabled") is False:
            continue
        out.append(parse_obstacle(obs))
    return tuple(out)


def compile_obstacle_table(obstacles: Union[Sequence[Any], ObstacleTable]) -> ObstacleTable:
    """Returns a cached precompiled ObstacleTable for static obstacle geometry."""
    if isinstance(obstacles, ObstacleTable):
        return obstacles
    norm = normalize_obstacles(obstacles)
    cached = _OBSTACLE_TABLE_CACHE.get(norm)
    if cached is not None:
        _OBSTACLE_TABLE_CACHE.move_to_end(norm)
        return cached
    tbl = ObstacleTable(norm)
    _OBSTACLE_TABLE_CACHE[norm] = tbl
    if len(_OBSTACLE_TABLE_CACHE) > _MAX_TABLE_CACHE:
        _OBSTACLE_TABLE_CACHE.popitem(last=False)
    return tbl


def is_point_in_bounds(p: np.ndarray, bounds: Tuple[float, float, float, float, float, float]) -> bool:
    """Returns True if 3D point lies within [x_min, x_max] x [y_min, y_max] x [z_min, z_max]."""
    x_min, x_max, y_min, y_max, z_min, z_max = bounds
    return bool(x_min <= p[0] <= x_max and y_min <= p[1] <= y_max and z_min <= p[2] <= z_max)


def is_point_valid_3d(
    p: Any,
    obstacles: Union[Sequence[Any], ObstacleTable],
    bounds: Optional[Tuple[float, float, float, float, float, float]] = None,
    margin: float = 0.0,
) -> bool:
    """Checks bounds and strict containment outside inflated 3D cylinder/sphere volumes."""
    px, py, pz = float(p[0]), float(p[1]), float(p[2])
    if bounds is not None:
        x_min, x_max, y_min, y_max, z_min, z_max = bounds
        if not (x_min <= px <= x_max and y_min <= py <= y_max and z_min <= pz <= z_max):
            return False

    obs_seq = obstacles.obstacles if isinstance(obstacles, ObstacleTable) else obstacles
    for raw_obs in obs_seq:
        if isinstance(raw_obs, NormalizedObstacle):
            obs = raw_obs
        else:
            if isinstance(raw_obs, dict) and raw_obs.get("enabled") is False:
                continue
            obs = parse_obstacle(raw_obs)
        eff_r = obs.radius + margin
        if obs.kind == "sphere":
            if abs(px - obs.cx) >= eff_r or abs(py - obs.cy) >= eff_r or abs(pz - obs.cz) >= eff_r:
                continue
            dx = px - obs.cx
            dy = py - obs.cy
            dz = pz - obs.cz
            if (dx * dx + dy * dy + dz * dz) < (eff_r * eff_r):
                return False
        else:
            if pz > (obs.z_max + margin) or pz < (obs.z_min - margin):
                continue
            if abs(px - obs.cx) >= eff_r or abs(py - obs.cy) >= eff_r:
                continue
            dx = px - obs.cx
            dy = py - obs.cy
            if (dx * dx + dy * dy) < (eff_r * eff_r):
                return False
    return True


def check_segment_cylinder_3d(
    p0: Any,
    p1: Any,
    cx: float,
    cy: float,
    r: float,
    z_min: float,
    z_max: float,
    margin: float = 0.0,
) -> Tuple[bool, float]:
    """Exact continuous 3D intersection between segment p0->p1 and inflated finite cylinder."""
    eff_r = r + margin
    eff_z_min = z_min - margin
    eff_z_max = z_max + margin

    p0x, p0y, p0z = float(p0[0]), float(p0[1]), float(p0[2])
    p1x, p1y, p1z = float(p1[0]), float(p1[1]), float(p1[2])

    min_z, max_z = (p0z, p1z) if p0z <= p1z else (p1z, p0z)
    if min_z > eff_z_max or max_z < eff_z_min:
        return False, 1.0
    min_x, max_x = (p0x, p1x) if p0x <= p1x else (p1x, p0x)
    if max_x < (cx - eff_r) or min_x > (cx + eff_r):
        return False, 1.0
    min_y, max_y = (p0y, p1y) if p0y <= p1y else (p1y, p0y)
    if max_y < (cy - eff_r) or min_y > (cy + eff_r):
        return False, 1.0

    dz = p1z - p0z
    if abs(dz) < 1e-8:
        if eff_z_min <= p0z <= eff_z_max:
            t_z1, t_z2 = -float("inf"), float("inf")
        else:
            return False, 1.0
    else:
        t_a = (eff_z_min - p0z) / dz
        t_b = (eff_z_max - p0z) / dz
        t_z1, t_z2 = (t_a, t_b) if t_a <= t_b else (t_b, t_a)

    dx = p1x - p0x
    dy = p1y - p0y
    fx = p0x - cx
    fy = p0y - cy
    a_xy = dx * dx + dy * dy

    if a_xy < 1e-10:
        if (fx * fx + fy * fy) <= eff_r * eff_r:
            t_xy1, t_xy2 = -float("inf"), float("inf")
        else:
            return False, 1.0
    else:
        b_xy = 2.0 * (fx * dx + fy * dy)
        c_xy = (fx * fx + fy * fy) - eff_r * eff_r
        disc_xy = b_xy * b_xy - 4.0 * a_xy * c_xy
        if disc_xy < 0.0:
            return False, 1.0
        sqrt_d = math.sqrt(disc_xy)
        inv_2a = 0.5 / a_xy
        t_xy1 = (-b_xy - sqrt_d) * inv_2a
        t_xy2 = (-b_xy + sqrt_d) * inv_2a

    t_enter = max(0.0, t_z1, t_xy1)
    t_exit = min(1.0, t_z2, t_xy2)
    if t_enter <= t_exit:
        return True, float(t_enter)
    return False, 1.0


def check_segment_sphere_3d(
    p0: Any,
    p1: Any,
    cx: float,
    cy: float,
    cz: float,
    r: float,
    margin: float = 0.0,
) -> Tuple[bool, float]:
    """Exact continuous 3D intersection between segment p0->p1 and inflated sphere."""
    eff_r = r + margin
    p0x, p0y, p0z = float(p0[0]), float(p0[1]), float(p0[2])
    p1x, p1y, p1z = float(p1[0]), float(p1[1]), float(p1[2])

    min_x, max_x = (p0x, p1x) if p0x <= p1x else (p1x, p0x)
    if max_x < (cx - eff_r) or min_x > (cx + eff_r):
        return False, 1.0
    min_y, max_y = (p0y, p1y) if p0y <= p1y else (p1y, p0y)
    if max_y < (cy - eff_r) or min_y > (cy + eff_r):
        return False, 1.0
    min_z, max_z = (p0z, p1z) if p0z <= p1z else (p1z, p0z)
    if max_z < (cz - eff_r) or min_z > (cz + eff_r):
        return False, 1.0

    fx = p0x - cx
    fy = p0y - cy
    fz = p0z - cz
    if (fx * fx + fy * fy + fz * fz) <= eff_r * eff_r:
        return True, 0.0

    dx = p1x - p0x
    dy = p1y - p0y
    dz = p1z - p0z
    a = dx * dx + dy * dy + dz * dz
    if a < 1e-10:
        return False, 1.0

    b = 2.0 * (fx * dx + fy * dy + fz * dz)
    c_val = (fx * fx + fy * fy + fz * fz) - eff_r * eff_r
    disc = b * b - 4.0 * a * c_val
    if disc < 0.0:
        return False, 1.0

    sqrt_d = math.sqrt(disc)
    inv_2a = 0.5 / a
    t1 = (-b - sqrt_d) * inv_2a
    t2 = (-b + sqrt_d) * inv_2a
    t_enter = max(0.0, t1)
    t_exit = min(1.0, t2)
    if t_enter <= t_exit:
        return True, float(t_enter)
    return False, 1.0


def segment_intersects_any_obstacle_3d(
    p0: Any,
    p1: Any,
    obstacles: Union[Sequence[Any], ObstacleTable],
    margin: float = 0.0,
) -> bool:
    """Returns True if continuous 3D segment p0->p1 intersects any inflated obstacle."""
    obs_seq = obstacles.obstacles if isinstance(obstacles, ObstacleTable) else obstacles
    for raw_obs in obs_seq:
        if isinstance(raw_obs, NormalizedObstacle):
            obs = raw_obs
        else:
            if isinstance(raw_obs, dict) and raw_obs.get("enabled") is False:
                continue
            obs = parse_obstacle(raw_obs)
        if obs.kind == "sphere":
            hit, _ = check_segment_sphere_3d(p0, p1, obs.cx, obs.cy, obs.cz, obs.radius, margin=margin)
        else:
            hit, _ = check_segment_cylinder_3d(
                p0, p1, obs.cx, obs.cy, obs.radius, obs.z_min, obs.z_max, margin=margin
            )
        if hit:
            return True
    return False


def _surface_dist_vec_scalars(
    px: float,
    py: float,
    pz: float,
    obs: NormalizedObstacle,
    margin: float = 0.0,
) -> Tuple[float, float, float, float]:
    """Allocation-free scalar 3D signed distance & surface vector from point to NormalizedObstacle."""
    if obs.kind == "sphere":
        dx = obs.cx - px
        dy = obs.cy - py
        dz = obs.cz - pz
        d_center = math.sqrt(dx * dx + dy * dy + dz * dz)
        d_surf = d_center - obs.radius
        if d_center > 1e-6:
            scale = (d_center - obs.radius) / d_center
            return d_surf - margin, dx * scale, dy * scale, dz * scale
        return d_surf - margin, obs.radius, 0.0, 0.0

    dx_c = px - obs.cx
    dy_c = py - obs.cy
    d_xy = math.hypot(dx_c, dy_c)
    if d_xy > obs.radius:
        inv_xy = obs.radius / d_xy
        vx = (obs.cx + dx_c * inv_xy) - px
        vy = (obs.cy + dy_c * inv_xy) - py
        delta_xy = d_xy - obs.radius
    else:
        vx = 0.0
        vy = 0.0
        delta_xy = 0.0

    if pz > obs.z_max:
        vz = obs.z_max - pz
        delta_z = pz - obs.z_max
    elif pz < obs.z_min:
        vz = obs.z_min - pz
        delta_z = obs.z_min - pz
    else:
        vz = 0.0
        delta_z = 0.0

    if delta_xy > 0.0 or delta_z > 0.0:
        return math.hypot(delta_xy, delta_z) - margin, vx, vy, vz

    d_radial = obs.radius - d_xy
    d_top = obs.z_max - pz
    d_bot = pz - obs.z_min
    m_inside = min(d_radial, d_top, d_bot)
    d_surf = -m_inside
    if m_inside == d_radial:
        if d_xy > 1e-6:
            ux, uy = dx_c / d_xy, dy_c / d_xy
        else:
            ux, uy = 1.0, 0.0
        return d_surf - margin, (obs.cx + ux * obs.radius) - px, (obs.cy + uy * obs.radius) - py, 0.0
    if m_inside == d_top:
        return d_surf - margin, 0.0, 0.0, obs.z_max - pz
    return d_surf - margin, 0.0, 0.0, obs.z_min - pz


def obstacle_surface_distance_and_vector_3d(
    pos: np.ndarray,
    raw_obs: Any,
    margin: float = 0.0,
) -> Tuple[float, np.ndarray]:
    """Computes exact 3D signed distance from pos to obstacle surface and 3D vector to closest surface point."""
    obs = raw_obs if isinstance(raw_obs, NormalizedObstacle) else parse_obstacle(raw_obs)
    d_val, vx, vy, vz = _surface_dist_vec_scalars(
        float(pos[0]), float(pos[1]), float(pos[2]), obs, margin=margin
    )
    return float(d_val), np.array([vx, vy, vz], dtype=np.float32)


def obstacle_outward_normal_3d(
    pos: Any,
    raw_obs: Any,
    margin: float = 0.0,
) -> Tuple[float, np.ndarray]:
    """Returns `(d_surface - margin, unit_outward_normal)` pointing away from obstacle even when inside skin."""
    obs = raw_obs if isinstance(raw_obs, NormalizedObstacle) else parse_obstacle(raw_obs)
    px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
    d_val, vx, vy, vz = _surface_dist_vec_scalars(px, py, pz, obs, margin=margin)
    if obs.kind == "sphere":
        ox, oy, oz = px - obs.cx, py - obs.cy, pz - obs.cz
        onorm = math.sqrt(ox * ox + oy * oy + oz * oz)
        if onorm > 1e-6:
            return float(d_val), np.array([ox / onorm, oy / onorm, oz / onorm], dtype=np.float32)
        return float(d_val), np.array([1.0, 0.0, 0.0], dtype=np.float32)

    d_phys = d_val + float(margin)
    v_norm = math.sqrt(vx * vx + vy * vy + vz * vz)
    if d_phys >= 0.0 and v_norm > 1e-6:
        # Outside physical obstacle: vec_to_surf points toward surface -> negate for outward normal
        return float(d_val), np.array([-vx / v_norm, -vy / v_norm, -vz / v_norm], dtype=np.float32)
    if d_phys < 0.0 and v_norm > 1e-6:
        # Inside physical cylinder: vec_to_surf points from interior pos toward exit surface -> same sign is outward!
        return float(d_val), np.array([vx / v_norm, vy / v_norm, vz / v_norm], dtype=np.float32)
    ox, oy = px - obs.cx, py - obs.cy
    r_xy = math.hypot(ox, oy)
    if r_xy > 1e-6:
        return float(d_val), np.array([ox / r_xy, oy / r_xy, 0.0], dtype=np.float32)
    return float(d_val), np.array([1.0, 0.0, 0.0], dtype=np.float32)


def nearest_and_sensed_obstacles_3d(
    pos: Any,
    obstacles: Union[Sequence[Any], ObstacleTable],
    sensing_radius: float = 25.0,
    margin: float = 0.0,
) -> Tuple[float, float, float, float, List[Tuple[float, float, float, float, NormalizedObstacle]]]:
    """Single-pass allocation-light computation of global min obstacle clearance + local sensed list.

    Returns:
        (min_clear, nearest_vx, nearest_vy, nearest_vz, sensed_entries)
        where each entry in sensed_entries is `(d_surf, vx, vy, vz, NormalizedObstacle)` sorted ascending.
    """
    px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
    obs_seq = obstacles.obstacles if isinstance(obstacles, ObstacleTable) else normalize_obstacles(obstacles)
    if not obs_seq:
        return 50.0, 0.0, 0.0, 0.0, []

    min_c = float("inf")
    nvx = nvy = nvz = 0.0
    sensed: List[Tuple[float, float, float, float, NormalizedObstacle]] = []

    for obs in obs_seq:
        d_s, vx, vy, vz = _surface_dist_vec_scalars(px, py, pz, obs, margin=margin)
        if d_s < min_c:
            min_c = d_s
            nvx, nvy, nvz = vx, vy, vz
        if d_s <= sensing_radius:
            sensed.append((d_s, vx, vy, vz, obs))

    if len(sensed) > 1:
        sensed.sort(key=lambda item: item[0])
    if min_c == float("inf"):
        min_c = 50.0
    return float(min_c), float(nvx), float(nvy), float(nvz), sensed


def compute_min_obstacle_clearance_3d(
    pos: Any,
    obstacles: Union[Sequence[Any], ObstacleTable],
    margin: float = 2.0,
    default_if_empty: float = 50.0,
) -> float:
    """Computes minimum 3D continuous signed surface clearance (d_surface - margin) across all obstacles."""
    obs_seq = obstacles.obstacles if isinstance(obstacles, ObstacleTable) else obstacles
    if not obs_seq:
        return float(default_if_empty)
    px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
    best = float("inf")
    for raw_obs in obs_seq:
        if isinstance(raw_obs, NormalizedObstacle):
            obs = raw_obs
        else:
            if isinstance(raw_obs, dict) and raw_obs.get("enabled") is False:
                continue
            obs = parse_obstacle(raw_obs)
        d_s, _, _, _ = _surface_dist_vec_scalars(px, py, pz, obs, margin=margin)
        if d_s < best:
            best = d_s
    return float(best) if best < float("inf") else float(default_if_empty)


def segment_to_segment_min_distance_3d(
    a0: Any,
    a1: Any,
    b0: Any,
    b1: Any,
) -> float:
    """Exact continuous minimum Euclidean 3D distance between synchronized linear trajectories a(t), b(t) for t in [0,1]."""
    r0x = float(a0[0]) - float(b0[0])
    r0y = float(a0[1]) - float(b0[1])
    r0z = float(a0[2]) - float(b0[2])

    drx = (float(a1[0]) - float(b1[0])) - r0x
    dry = (float(a1[1]) - float(b1[1])) - r0y
    drz = (float(a1[2]) - float(b1[2])) - r0z

    delta_sq = drx * drx + dry * dry + drz * drz
    if delta_sq < 1e-12:
        return math.sqrt(r0x * r0x + r0y * r0y + r0z * r0z)
    t_star = -(r0x * drx + r0y * dry + r0z * drz) / delta_sq
    if t_star < 0.0:
        t_star = 0.0
    elif t_star > 1.0:
        t_star = 1.0
    cx = r0x + t_star * drx
    cy = r0y + t_star * dry
    cz = r0z + t_star * drz
    return math.sqrt(cx * cx + cy * cy + cz * cz)


def segment_min_obstacle_clearance_3d(
    p0: Any,
    p1: Any,
    obstacles: Union[Sequence[Any], ObstacleTable],
    margin: float = 0.0,
    default_if_empty: float = 50.0,
) -> float:
    """Computes continuous minimum 3D surface clearance along linear segment p0->p1 over t in [0, 1]."""
    obs_seq = obstacles.obstacles if isinstance(obstacles, ObstacleTable) else normalize_obstacles(obstacles)
    if not obs_seq:
        return float(default_if_empty)

    p0x, p0y, p0z = float(p0[0]), float(p0[1]), float(p0[2])
    p1x, p1y, p1z = float(p1[0]), float(p1[1]), float(p1[2])
    dx = p1x - p0x
    dy = p1y - p0y
    dz = p1z - p0z
    d2_xyz = dx * dx + dy * dy + dz * dz
    d2_xy = dx * dx + dy * dy
    seg_len = math.sqrt(d2_xyz)
    seg_min_x, seg_max_x = (p0x, p1x) if p0x <= p1x else (p1x, p0x)
    seg_min_y, seg_max_y = (p0y, p1y) if p0y <= p1y else (p1y, p0y)
    seg_min_z, seg_max_z = (p0z, p1z) if p0z <= p1z else (p1z, p0z)

    best = float("inf")
    for obs in obs_seq:
        if best < float("inf"):
            bx = (obs.cx - obs.radius - seg_max_x) if seg_max_x < (obs.cx - obs.radius) else ((seg_min_x - (obs.cx + obs.radius)) if seg_min_x > (obs.cx + obs.radius) else 0.0)
            by = (obs.cy - obs.radius - seg_max_y) if seg_max_y < (obs.cy - obs.radius) else ((seg_min_y - (obs.cy + obs.radius)) if seg_min_y > (obs.cy + obs.radius) else 0.0)
            bz = (obs.z_min - seg_max_z) if seg_max_z < obs.z_min else ((seg_min_z - obs.z_max) if seg_min_z > obs.z_max else 0.0)
            if (bx - margin >= best) or (by - margin >= best) or (bz - margin >= best):
                continue
        if obs.kind == "sphere":
            # Analytical minimum of distance from segment to sphere center minus radius
            if d2_xyz > 1e-12:
                t_s = ((obs.cx - p0x) * dx + (obs.cy - p0y) * dy + (obs.cz - p0z) * dz) / d2_xyz
                if t_s < 0.0:
                    t_s = 0.0
                elif t_s > 1.0:
                    t_s = 1.0
            else:
                t_s = 0.0
            qx = p0x + t_s * dx - obs.cx
            qy = p0y + t_s * dy - obs.cy
            qz = p0z + t_s * dz - obs.cz
            d_surf = math.sqrt(qx * qx + qy * qy + qz * qz) - obs.radius - margin
            if d_surf < best:
                best = d_surf
        else:
            # Critical parameter points along t in [0, 1]: endpoints, XY closest approach, Z cap planes
            t_cands = [0.0, 0.25, 0.5, 0.75, 1.0]
            if d2_xy > 1e-12:
                t_xy = ((obs.cx - p0x) * dx + (obs.cy - p0y) * dy) / d2_xy
                if 0.0 < t_xy < 1.0:
                    t_cands.append(t_xy)
            if abs(dz) > 1e-8:
                tz1 = (obs.z_min - p0z) / dz
                tz2 = (obs.z_max - p0z) / dz
                if 0.0 < tz1 < 1.0:
                    t_cands.append(tz1)
                if 0.0 < tz2 < 1.0:
                    t_cands.append(tz2)

            local_min = float("inf")
            for t in t_cands:
                d_s, _, _, _ = _surface_dist_vec_scalars(
                    p0x + t * dx, p0y + t * dy, p0z + t * dz, obs, margin=margin
                )
                if d_s < local_min:
                    local_min = d_s
            if -margin <= local_min <= (0.25 * seg_len + 0.5):
                # Double-check exact continuous cylinder intersection in case thin chord entered between samples
                hit, t_hit = check_segment_cylinder_3d(
                    p0, p1, obs.cx, obs.cy, obs.radius, obs.z_min, obs.z_max, margin=margin
                )
                if hit:
                    d_hit, _, _, _ = _surface_dist_vec_scalars(
                        p0x + t_hit * dx, p0y + t_hit * dy, p0z + t_hit * dz, obs, margin=margin
                    )
                    if d_hit < local_min:
                        local_min = min(0.0, d_hit)
            if local_min < best:
                best = local_min

    return float(best) if best < float("inf") else float(default_if_empty)
