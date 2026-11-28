"""Shared 3D obstacle geometry, exact continuous intersection, and signed distance utilities.

Supports finite-height cylinders and 3D spheres uniformly across planners,
safety filters, observation builders, environments, and the simulator.
"""

from dataclasses import dataclass
import math
from typing import Any, List, Optional, Sequence, Tuple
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

    if len(obs) == 5:
        # 5-element sequence represents a sphere: (cx, cy, cz, radius, *_ignored)
        cx, cy, cz, r = float(obs[0]), float(obs[1]), float(obs[2]), float(obs[3])
        return NormalizedObstacle("sphere", cx, cy, cz, r, cz - r, cz + r)

    cx, cy, r, h = float(obs[0]), float(obs[1]), float(obs[2]), float(obs[3])
    return NormalizedObstacle("cylinder", cx, cy, 0.5 * h, r, 0.0, h)


def normalize_obstacles(obstacles: Sequence[Any]) -> Tuple[NormalizedObstacle, ...]:
    """Converts a sequence of obstacles (ignoring disabled dict entries) to canonical tuples."""
    out: List[NormalizedObstacle] = []
    for obs in obstacles:
        if isinstance(obs, dict) and obs.get("enabled") is False:
            continue
        out.append(parse_obstacle(obs))
    return tuple(out)


def is_point_in_bounds(p: np.ndarray, bounds: Tuple[float, float, float, float, float, float]) -> bool:
    """Returns True if 3D point lies within [x_min, x_max] x [y_min, y_max] x [z_min, z_max]."""
    x_min, x_max, y_min, y_max, z_min, z_max = bounds
    return bool(x_min <= p[0] <= x_max and y_min <= p[1] <= y_max and z_min <= p[2] <= z_max)


def is_point_valid_3d(
    p: Any,
    obstacles: Sequence[Any],
    bounds: Optional[Tuple[float, float, float, float, float, float]] = None,
    margin: float = 0.0,
) -> bool:
    """Checks bounds and strict containment outside inflated 3D cylinder/sphere volumes."""
    px, py, pz = float(p[0]), float(p[1]), float(p[2])
    if bounds is not None:
        x_min, x_max, y_min, y_max, z_min, z_max = bounds
        if not (x_min <= px <= x_max and y_min <= py <= y_max and z_min <= pz <= z_max):
            return False

    for raw_obs in obstacles:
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
            eff_z_min = obs.z_min - margin
            eff_z_max = obs.z_max + margin
            if pz > eff_z_max or pz < eff_z_min:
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
    obstacles: Sequence[Any],
    margin: float = 0.0,
) -> bool:
    """Returns True if continuous 3D segment p0->p1 intersects any inflated obstacle."""
    for raw_obs in obstacles:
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


def obstacle_surface_distance_and_vector_3d(
    pos: np.ndarray,
    raw_obs: Any,
    margin: float = 0.0,
) -> Tuple[float, np.ndarray]:
    """Computes exact 3D signed distance from pos to obstacle surface and 3D vector to closest surface point.

    Returns:
        (signed_clearance_with_margin, vec_from_pos_to_closest_surface_point)
        where signed_clearance_with_margin = d_surface - margin (< 0 means inside inflated obstacle).
    """
    obs = parse_obstacle(raw_obs)
    px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])

    if obs.kind == "sphere":
        dx = obs.cx - px
        dy = obs.cy - py
        dz = obs.cz - pz
        d_center = math.sqrt(dx * dx + dy * dy + dz * dz)
        d_surf = d_center - obs.radius
        if d_center > 1e-6:
            ux, uy, uz = dx / d_center, dy / d_center, dz / d_center
            # Surface point is along line from center toward pos
            surf_pt = np.array(
                [obs.cx - ux * obs.radius, obs.cy - uy * obs.radius, obs.cz - uz * obs.radius],
                dtype=np.float32,
            )
            vec = surf_pt - np.asarray(pos, dtype=np.float32)
        else:
            vec = np.array([obs.radius, 0.0, 0.0], dtype=np.float32)
        return float(d_surf - margin), vec

    # Finite cylinder [z_min, z_max], center (cx, cy), radius r
    dx_c = px - obs.cx
    dy_c = py - obs.cy
    d_xy = math.hypot(dx_c, dy_c)

    if d_xy > obs.radius:
        closest_x = obs.cx + obs.radius * (dx_c / d_xy)
        closest_y = obs.cy + obs.radius * (dy_c / d_xy)
        delta_xy = d_xy - obs.radius
    else:
        closest_x = px
        closest_y = py
        delta_xy = 0.0

    if pz > obs.z_max:
        closest_z = obs.z_max
        delta_z = pz - obs.z_max
    elif pz < obs.z_min:
        closest_z = obs.z_min
        delta_z = obs.z_min - pz
    else:
        closest_z = pz
        delta_z = 0.0

    if delta_xy > 0.0 or delta_z > 0.0:
        d_surf = math.hypot(delta_xy, delta_z)
        vec = np.array([closest_x - px, closest_y - py, closest_z - pz], dtype=np.float32)
    else:
        # Inside cylinder: distance to nearest wall or cap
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
            vec = np.array([(obs.cx + ux * obs.radius) - px, (obs.cy + uy * obs.radius) - py, 0.0], dtype=np.float32)
        elif m_inside == d_top:
            vec = np.array([0.0, 0.0, obs.z_max - pz], dtype=np.float32)
        else:
            vec = np.array([0.0, 0.0, obs.z_min - pz], dtype=np.float32)

    return float(d_surf - margin), vec


def compute_min_obstacle_clearance_3d(
    pos: np.ndarray,
    obstacles: Sequence[Any],
    margin: float = 2.0,
    default_if_empty: float = 50.0,
) -> float:
    """Computes minimum 3D continuous signed surface clearance (d_surface - margin) across all obstacles."""
    clearances = []
    p_arr = np.asarray(pos, dtype=np.float32)
    for raw_obs in obstacles:
        if isinstance(raw_obs, dict) and raw_obs.get("enabled") is False:
            continue
        d_clear, _ = obstacle_surface_distance_and_vector_3d(p_arr, raw_obs, margin=margin)
        clearances.append(d_clear)
    return float(min(clearances)) if clearances else float(default_if_empty)
