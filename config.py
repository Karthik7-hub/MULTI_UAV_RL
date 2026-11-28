"""Configuration parameters for Multi-UAV 3D Navigation with HPA* and MAPPO.

Single source of truth for 3D airspace geometry, UAV kinematics and rotary-wing
propulsion aerodynamics, hierarchical path planning, local perception, navigation-only
rewards, and MARL training hyperparameters.
"""

from dataclasses import dataclass, field
from typing import List, Tuple

ENV_PRESETS = {
    "benchmark": [
        (142.5, 100.0, 10.0, 80.0),  # East corridor
        (100.0, 142.5, 10.0, 85.0),  # North corridor
        (57.5, 100.0, 10.0, 80.0),   # West corridor
        (100.0, 57.5, 10.0, 75.0),   # South corridor
    ],
    "metropolis": [
        (140.0, 100.0, 10.0, 85.0),
        (100.0, 140.0, 10.0, 90.0),
        (60.0, 100.0, 10.0, 80.0),
        (100.0, 60.0, 10.0, 75.0),
        (135.0, 135.0, 11.0, 92.0),
        (65.0, 135.0, 12.0, 88.0),
        (65.0, 65.0, 11.0, 82.0),
        (135.0, 65.0, 12.0, 86.0),
        (165.0, 145.0, 10.0, 70.0),
        (35.0, 145.0, 9.0, 75.0),
        (35.0, 55.0, 10.0, 68.0),
        (165.0, 55.0, 9.0, 72.0),
        (145.0, 165.0, 8.0, 65.0),
        (55.0, 165.0, 8.0, 78.0),
        (55.0, 35.0, 9.0, 60.0),
        (145.0, 35.0, 8.0, 70.0),
        (175.0, 100.0, 8.0, 55.0),
        (100.0, 175.0, 8.0, 60.0),
        (25.0, 100.0, 8.0, 50.0),
        (100.0, 25.0, 8.0, 55.0),
    ],
    "chokepoint": [
        (142.5, 112.0, 7.0, 90.0),
        (142.5, 88.0, 7.0, 90.0),
        (57.5, 112.0, 7.0, 90.0),
        (57.5, 88.0, 7.0, 90.0),
        (112.0, 142.5, 7.0, 90.0),
        (88.0, 142.5, 7.0, 90.0),
        (112.0, 57.5, 7.0, 90.0),
        (88.0, 57.5, 7.0, 90.0),
    ],
    "canyon": [
        (100.0, 60.0, 24.0, 90.0),
        (100.0, 140.0, 24.0, 90.0),
        (80.0, 100.0, 12.0, 80.0),
    ],
    "maze": [
        (50.0, 60.0, 14.0, 80.0),
        (90.0, 40.0, 15.0, 80.0),
        (140.0, 60.0, 16.0, 80.0),
        (70.0, 110.0, 18.0, 80.0),
        (120.0, 110.0, 15.0, 80.0),
        (160.0, 120.0, 14.0, 80.0),
        (60.0, 160.0, 16.0, 80.0),
        (110.0, 170.0, 15.0, 80.0),
    ],
    "spheres": [
        {"type": "sphere", "cx": 65.0, "cy": 65.0, "cz": 35.0, "radius": 18.0},
        {"type": "cylinder", "cx": 120.0, "cy": 75.0, "radius": 16.0, "height": 85.0},
        {"type": "sphere", "cx": 95.0, "cy": 115.0, "cz": 40.0, "radius": 20.0},
        {"type": "cylinder", "cx": 135.0, "cy": 135.0, "radius": 15.0, "height": 75.0},
        {"type": "sphere", "cx": 155.0, "cy": 90.0, "cz": 50.0, "radius": 16.0},
    ],
    "empty": [],
}


@dataclass
class AirspaceConfig:
    """3D Airspace boundaries and cylindrical/spherical obstacle specifications."""

    preset_name: str = "benchmark"
    x_min: float = 0.0
    x_max: float = 200.0
    y_min: float = 0.0
    y_max: float = 200.0
    z_min: float = 0.0
    z_max: float = 100.0
    obstacles: List = field(default_factory=lambda: [
        (142.5, 100.0, 10.0, 80.0),
        (100.0, 142.5, 10.0, 85.0),
        (57.5, 100.0, 10.0, 80.0),
        (100.0, 57.5, 10.0, 75.0),
    ])
    mission_center: Tuple[float, float, float] = (100.0, 100.0, 50.0)


@dataclass
class UAVPhysicsConfig:
    """Physical UAV kinematics, safety thresholds, and Zeng et al. (2019) propulsion constants."""

    num_uavs: int = 4
    delta_t: float = 1.0
    v_max: float = 15.0
    v_initial: float = 0.0
    mass: float = 1.5
    d_safe: float = 8.0
    obstacle_margin: float = 2.0
    reach_tolerance: float = 5.0
    deadband_radius: float = 5.0  # Matched to reach_tolerance so arrival implies stable hold
    stop_on_arrival: bool = True
    start_radius: float = 65.0
    station_radius: float = 20.0
    terminate_on_arrival: bool = True
    terminate_on_collision: bool = False
    enable_safety_filter: bool = True

    # Zeng et al. (2019) Rotary-Wing Propulsion Constants
    P_0: float = 79.86
    P_i: float = 88.63
    U_tip: float = 120.0
    v_0: float = 4.03
    d_0: float = 0.6
    rho: float = 1.225
    s: float = 0.05
    A: float = 0.5


@dataclass
class PlannerConfig:
    """Global 3D path planning (HPA* / flat A*) and Pure Pursuit tracking parameters."""

    planner_type: str = "hpa"  # 'hpa' (portal-based 3D HPA*) or 'astar' (flat 3D A*)
    region_size: float = 25.0
    voxel_resolution: float = 5.0
    lookahead_dist: float = 10.0
    decel_dist: float = 15.0
    num_waypoints_k: int = 3
    replan_deviation_threshold: float = 20.0
    stall_steps_threshold: int = 5
    max_abstract_expansions: int = 20000
    max_fine_expansions: int = 50000


@dataclass
class PerceptionControlConfig:
    """Local 3D receptive field and residual movement correction parameters."""

    sensing_radius: float = 25.0
    max_sensed_obstacles: int = 3
    residual_weight: float = 1.0
    residual_max_ratio: float = 0.3
    apply_terminal_damping: bool = True
    allow_single_uav_diagnostic: bool = False


@dataclass
class NavigationRewardConfig:
    """Normalized, navigation-only reward coefficients.

    Uses route-independent shaping by default for fair comparison across
    Pure MAPPO, IPPO, MADDPG, CPPO, A*+MAPPO, and HPA*+MAPPO.
    Setting `reward_mode='corridor_ablation'` enables HPA*/A* path-progress and
    path-deviation terms strictly as an explicit architectural ablation.
    """

    reward_mode: str = "route_independent"  # 'route_independent' or 'corridor_ablation'
    reward_sharing: str = "hybrid"          # 'team' or 'hybrid' (individual + team)
    team_weight: float = 0.5

    w_progress: float = 0.25         # Per-meter destination progress (detour-tolerant)
    w_path_progress: float = 0.25    # Used only in 'corridor_ablation' mode
    w_arrival: float = 15.0          # One-time milestone bonus per UAV arrival
    w_fleet_arrival: float = 25.0    # Shared bonus when all UAVs reach destinations
    w_obstacle_collision: float = -20.0
    w_peer_collision: float = -20.0
    w_intervention: float = -1.0
    w_near_obstacle: float = -0.5
    w_near_peer: float = -0.5
    w_boundary: float = -0.5
    w_energy: float = -0.001         # Propulsion energy penalty [1 / Joule]
    w_smoothness: float = -0.25      # Velocity change penalty ||dv|| / v_max
    w_time: float = -0.05            # Step time penalty per active non-arrived UAV
    w_deviation: float = -0.05       # Path deviation penalty (only in 'corridor_ablation')
    deviation_tolerance: float = 10.0


@dataclass
class MAPPOConfig:
    """Reinforcement learning hyperparameters for navigation-only MARL."""

    hidden_dim: int = 128
    critic_hidden_dim: int = 128
    actor_lr: float = 3e-4
    critic_lr: float = 1e-3
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    entropy_coef: float = 0.01
    value_loss_coef: float = 0.5
    max_grad_norm: float = 0.5
    ppo_epochs: int = 5
    batch_size: int = 128
    rollout_episodes: int = 4
    normalize_rewards: bool = False
    normalize_values: bool = False
    num_episodes: int = 1000
    episode_length: int = 100


@dataclass
class MasterConfig:
    """Consolidated navigation-only master configuration."""

    airspace: AirspaceConfig = field(default_factory=AirspaceConfig)
    physics: UAVPhysicsConfig = field(default_factory=UAVPhysicsConfig)
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    perception: PerceptionControlConfig = field(default_factory=PerceptionControlConfig)
    rewards: NavigationRewardConfig = field(default_factory=NavigationRewardConfig)
    mappo: MAPPOConfig = field(default_factory=MAPPOConfig)


def get_preset_config(preset: str = "benchmark", num_uavs: int = 4) -> MasterConfig:
    """Instantiates MasterConfig with a named obstacle preset and fleet size."""
    cfg = MasterConfig()
    cfg.physics.num_uavs = num_uavs
    cfg.airspace.preset_name = preset
    if preset in ENV_PRESETS:
        cfg.airspace.obstacles = [
            dict(o) if isinstance(o, dict) else tuple(o) for o in ENV_PRESETS[preset]
        ]
    if preset == "canyon":
        cfg.physics.station_radius = 70.0
        cfg.physics.start_radius = 90.0
    return cfg
