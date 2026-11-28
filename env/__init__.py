"""Navigation-Only Multi-UAV Environment Package."""

from env.aerodynamics import AerodynamicsModel
from env.geometry import (
    NormalizedObstacle,
    compute_min_obstacle_clearance_3d,
    is_point_valid_3d,
    normalize_obstacles,
    obstacle_surface_distance_and_vector_3d,
    parse_obstacle,
    segment_intersects_any_obstacle_3d,
)
from env.multi_uav_env import MultiUAVEnv
from env.safety_filter import SafetyFilter, compute_min_clearance
from env.astar_guided_env import AStarGuidedEnv, combine_guided_movement
from env.vec_env import SubprocVectorNavEnv, SyncVectorNavEnv, make_vec_env

__all__ = [
    "AStarGuidedEnv",
    "AerodynamicsModel",
    "MultiUAVEnv",
    "NormalizedObstacle",
    "SafetyFilter",
    "SubprocVectorNavEnv",
    "SyncVectorNavEnv",
    "combine_guided_movement",
    "compute_min_clearance",
    "compute_min_obstacle_clearance_3d",
    "is_point_valid_3d",
    "make_vec_env",
    "normalize_obstacles",
    "obstacle_surface_distance_and_vector_3d",
    "parse_obstacle",
    "segment_intersects_any_obstacle_3d",
]
