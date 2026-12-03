"""Configuration parameters for Multi-UAV 3D Navigation with HPA* and MAPPO.

Single source of truth for standardized navigation-only 3D airspace geometry,
UAV kinematics (5 m/s max speed, 2 m/s^2 max acceleration, 0.5 s timestep),
rotary-wing propulsion aerodynamics, hierarchical path planning, 25 m local
perception, progressive navigation rewards, and MARL training hyperparameters.
"""

from dataclasses import dataclass, field
from typing import List, Tuple

ENV_PRESETS = {
    "empty": [],
    "single_obstacle": [
        (100.0, 100.0, 14.0, 80.0),  # Single central cylinder blocking corridor
    ],
    "benchmark": [
        (142.5, 100.0, 10.0, 80.0),  # East building
        (100.0, 142.5, 10.0, 85.0),  # North building
        (57.5, 100.0, 10.0, 80.0),   # West building
        (100.0, 57.5, 10.0, 75.0),   # South building
    ],
    "eight_obstacles": [
        (50.0, 60.0, 14.0, 80.0),
        (90.0, 40.0, 15.0, 80.0),
        (140.0, 60.0, 16.0, 80.0),
        (70.0, 110.0, 18.0, 80.0),
        (120.0, 110.0, 15.0, 80.0),
        (160.0, 120.0, 14.0, 80.0),
        (60.0, 160.0, 16.0, 80.0),
        (110.0, 170.0, 15.0, 80.0),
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
    "spheres": [
        {"type": "sphere", "cx": 65.0, "cy": 65.0, "cz": 35.0, "radius": 18.0},
        {"type": "cylinder", "cx": 120.0, "cy": 75.0, "radius": 16.0, "height": 85.0},
        {"type": "sphere", "cx": 95.0, "cy": 115.0, "cz": 40.0, "radius": 20.0},
        {"type": "cylinder", "cx": 135.0, "cy": 135.0, "radius": 15.0, "height": 75.0},
        {"type": "sphere", "cx": 155.0, "cy": 90.0, "cz": 50.0, "radius": 16.0},
    ],
    "heldout_archipelago": [
        {"type": "cylinder", "cx": 72.0, "cy": 78.0, "radius": 12.0, "height": 82.0},
        {"type": "sphere", "cx": 128.0, "cy": 78.0, "cz": 42.0, "radius": 15.0},
        {"type": "cylinder", "cx": 75.0, "cy": 132.0, "radius": 11.0, "height": 76.0},
        {"type": "sphere", "cx": 130.0, "cy": 130.0, "cz": 52.0, "radius": 16.0},
        {"type": "cylinder", "cx": 100.0, "cy": 104.0, "radius": 9.0, "height": 58.0},
        {"type": "cylinder", "cx": 48.0, "cy": 105.0, "radius": 9.5, "height": 68.0},
        {"type": "cylinder", "cx": 154.0, "cy": 102.0, "radius": 9.5, "height": 70.0},
    ],
    "heldout_gauntlet": [
        {"type": "cylinder", "cx": 82.0, "cy": 58.0, "radius": 11.0, "height": 88.0},
        {"type": "cylinder", "cx": 82.0, "cy": 100.0, "radius": 10.5, "height": 88.0},
        {"type": "cylinder", "cx": 82.0, "cy": 142.0, "radius": 11.0, "height": 88.0},
        {"type": "cylinder", "cx": 124.0, "cy": 79.0, "radius": 11.0, "height": 86.0},
        {"type": "cylinder", "cx": 124.0, "cy": 121.0, "radius": 11.0, "height": 86.0},
        {"type": "sphere", "cx": 103.0, "cy": 100.0, "cz": 64.0, "radius": 12.0},
    ],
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
    obstacles: List = field(default_factory=lambda: list(ENV_PRESETS["benchmark"]))
    mission_center: Tuple[float, float, float] = (100.0, 100.0, 50.0)


@dataclass
class UAVPhysicsConfig:
    """Standardized UAV Flight Kinematics and Propulsion Parameters."""

    num_uavs: int = 4
    v_max: float = 5.0          # Standardized max airspeed (m/s)
    a_max: float = 2.0          # Maximum physical acceleration (m/s^2)
    delta_t: float = 0.5        # Standardized simulation timestep (s)
    d_safe: float = 5.0         # Minimum inter-UAV safe separation (m)
    obstacle_margin: float = 2.0  # Minimum physical obstacle clearance margin (m)
    reach_tolerance: float = 2.0  # Goal tolerance radius (m)
    deadband_radius: float = 2.0  # Absorbing station deadband matched to reach_tolerance
    stop_on_arrival: bool = True
    start_radius: float = 70.0    # Safely outside default building ring [32.5, 52.5] m
    station_radius: float = 20.0  # Safely inside default building ring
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

    planner_type: str = "hpa"
    region_size: float = 25.0
    voxel_resolution: float = 5.0
    lookahead_dist: float = 8.0
    decel_dist: float = 8.0  # Matches stopping distance v_max^2/(2*a_max)=6.25m cleanly
    num_waypoints_k: int = 3
    replan_deviation_threshold: float = 15.0
    stall_steps_threshold: int = 8
    max_abstract_expansions: int = 20000
    max_fine_expansions: int = 50000


@dataclass
class PerceptionControlConfig:
    """Local 3D receptive field and normalized residual movement correction parameters."""

    sensing_radius: float = 25.0
    max_sensed_obstacles: int = 3
    residual_weight: float = 1.0
    residual_max_ratio: float = 0.35
    apply_terminal_damping: bool = True
    allow_single_uav_diagnostic: bool = False


@dataclass
class NavigationRewardConfig:
    """Navigation-only reward weights supporting 'minimal' and 'shaped' profiles.

    `reward_profile='minimal'` implements pure first-principles shaping:
        R_i = w_progress * (d_prev - d_curr) + R_arrival - P_collision - P_time
    `reward_profile='shaped'` adds peer coordination, obstacle proximity,
    safety filter intervention, boundary, propulsion energy, and smoothness penalties.
    `reward_mode='corridor_ablation'` optionally adds HPA*/A* geodesic terms.
    """

    reward_profile: str = "minimal"        # 'minimal' or 'shaped'
    reward_mode: str = "route_independent" # 'route_independent' or 'corridor_ablation'
    reward_sharing: str = "matched_team"   # 'matched_team' or 'individual'

    w_progress: float = 1.0          # Progress weight per meter toward destination
    w_path_progress: float = 0.5     # Corridor ablation only
    w_arrival: float = 10.0          # One-time arrival bonus per UAV
    w_fleet_arrival: float = 20.0    # Shared bonus when all active UAVs arrive
    w_obstacle_collision: float = -15.0
    w_peer_collision: float = -15.0
    w_time: float = -0.05            # Step penalty per non-arrived UAV

    # Progressive shaping additions (used only when reward_profile == 'shaped')
    w_intervention: float = -0.75
    w_near_obstacle: float = -0.60
    w_near_peer: float = -0.80
    w_peer_cpa: float = -1.20
    w_residual_idle: float = -0.35
    w_residual_conflict: float = -0.02
    w_boundary: float = -0.30
    w_energy: float = -0.001
    w_smoothness: float = -0.15
    w_deviation: float = -0.05       # Corridor ablation only
    deviation_tolerance: float = 8.0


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
    normalize_values: bool = False
    num_episodes: int = 1000
    episode_length: int = 160        # 80.0 s physical budget at delta_t = 0.5 s


@dataclass
class MasterConfig:
    airspace: AirspaceConfig = field(default_factory=AirspaceConfig)
    physics: UAVPhysicsConfig = field(default_factory=UAVPhysicsConfig)
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    perception: PerceptionControlConfig = field(default_factory=PerceptionControlConfig)
    rewards: NavigationRewardConfig = field(default_factory=NavigationRewardConfig)
    mappo: MAPPOConfig = field(default_factory=MAPPOConfig)


def get_preset_config(preset: str = "benchmark", num_uavs: int = 4) -> MasterConfig:
    """Builds a MasterConfig initialized for one of ENV_PRESETS."""
    cfg = MasterConfig()
    key = preset.lower().strip()
    if key in ENV_PRESETS:
        cfg.airspace.preset_name = key
        cfg.airspace.obstacles = [
            dict(o) if isinstance(o, dict) else tuple(o) for o in ENV_PRESETS[key]
        ]
    cfg.physics.num_uavs = int(num_uavs)
    if cfg.physics.num_uavs == 1:
        cfg.perception.allow_single_uav_diagnostic = True
    return cfg
