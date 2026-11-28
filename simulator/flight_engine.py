"""Navigation-Only Synchronized 4-UAV Simulator Backend (`FlightEngine`).

Runs the exact same authoritative `MultiUAVEnv`, `AStarGuidedEnv`, `HierarchicalAStar`,
`AStar3DPlanner`, `SafetyFilter`, `AerodynamicsModel`, and MARL actors used in
training and benchmarking.

Enforces complete scientific & UI integrity:
- Zero MEC / offloading / task / edge-server fields anywhere.
- Simultaneous 4-UAV fleet execution by default (with explicit Single-UAV Diagnostic toggle).
- Strict checkpoint compatibility checking (`CHECKPOINT_NOT_LOADED` / `INCOMPATIBLE_CHECKPOINT`;
  never runs untrained random weights silently or substitutes another policy).
- Honest mission statuses (`GOAL_REACHED`, `PARTIAL_ARRIVAL`, `COLLISION`, `STALLED`,
  `TIMEOUT`, `NO_PATH_FOUND`) without labeling unfinished plans as green successes.
- Full frontend<->backend config sync (`bounds`, `region_size`, `voxel_resolution`,
  `sensing_radius`, `residual_weight`, `d_safe`, `obstacle_margin`).
"""

import glob
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from config import ENV_PRESETS, MasterConfig, get_preset_config
from env import AStarGuidedEnv, MultiUAVEnv
from env.geometry import compute_min_obstacle_clearance_3d, is_point_valid_3d, normalize_obstacles
from models import (
    AStarBaseline,
    AStarORCABaseline,
    CPPOAgent,
    HPABaseline,
    IncompatibleCheckpointError,
    IPPOAgent,
    MADDPGAgent,
    MAPPOAgent,
    RRTStarBaseline,
    SAPFBaseline,
)
from utils.device import DeviceManager, set_global_seeds


UAV_COLORS = ["#0284c7", "#8b5cf6", "#f59e0b", "#10b981"]

CLASSICAL_PLANNERS = {"hpa", "astar", "astar_orca", "rrt_star", "sapf"}
RL_PLANNERS = {"mappo_pure", "ippo", "maddpg", "cppo", "astar_mappo", "hpa_mappo"}

PLANNER_LABELS = {
    "hpa": "Portal 3D HPA* + Pure Pursuit",
    "astar": "Flat 3D A* + Pure Pursuit",
    "astar_orca": "3D A* + ORCA (Cooperative Classical)",
    "rrt_star": "3D RRT* + Pure Pursuit",
    "sapf": "3D SAPF (Artificial Potential Field)",
    "hpa_mappo": "Portal 3D HPA* + MAPPO Residual",
    "astar_mappo": "Flat 3D A* + MAPPO Residual",
    "mappo_pure": "Pure MAPPO (CTDE)",
    "ippo": "IPPO (DTDE)",
    "maddpg": "MADDPG (Off-Policy)",
    "cppo": "CPPO (CTCE)",
}


def discover_nav_checkpoints(search_root: str = "results/nav_only/checkpoints") -> List[Dict[str, Any]]:
    """Lists compatible `nav_only_v1` checkpoints found cleanly on disk."""
    found: List[Dict[str, Any]] = []
    if not os.path.isdir(search_root):
        return found
    pattern = os.path.join(search_root, "**", "*.pt")
    device = DeviceManager.select_device("cpu")
    for pt_path in sorted(glob.glob(pattern, recursive=True)):
        try:
            ckpt = DeviceManager.safe_load_checkpoint(pt_path, device)
            if isinstance(ckpt, dict) and ckpt.get("schema_version") == "nav_only_v1":
                found.append({
                    "path": pt_path.replace("\\", "/"),
                    "name": os.path.relpath(pt_path, search_root).replace("\\", "/"),
                    "algorithm": ckpt.get("algorithm"),
                    "policy_variant": ckpt.get("policy_variant"),
                    "obs_dim": ckpt.get("obs_dim"),
                    "state_dim": ckpt.get("state_dim"),
                    "num_uavs": ckpt.get("num_uavs"),
                    "hidden_dim": ckpt.get("hidden_dim"),
                    "critic_hidden_dim": ckpt.get("critic_hidden_dim"),
                    "has_path_context": ckpt.get("has_path_context"),
                    "planner_type": ckpt.get("planner_type", "none"),
                })
        except Exception:
            continue
    return found


def _default_starts_goals(cfg: MasterConfig, num_uavs: int, seed: int = 42) -> Tuple[List[List[float]], List[List[float]]]:
    """Computes validated obstacle-free default start and goal lists for `num_uavs`."""
    env = MultiUAVEnv(cfg=cfg, has_path_context=False)
    env.reset(seed=seed, scenario_mode="default")
    starts = [[round(float(x), 2) for x in env.positions[j]] for j in range(num_uavs)]
    goals = [[round(float(x), 2) for x in env.stations[j]] for j in range(num_uavs)]
    return starts, goals


class FlightEngine:
    """Authoritative Navigation-Only Multi-UAV Simulation Engine for WebGL Visualizer."""

    def __init__(self, checkpoint_root: str = "results/nav_only/checkpoints"):
        self.checkpoint_root = checkpoint_root

    @staticmethod
    def _build_cfg(payload: Dict[str, Any]) -> MasterConfig:
        preset = str(payload.get("preset", "benchmark")).lower()
        if preset not in ENV_PRESETS:
            preset = "benchmark"
        cfg = get_preset_config(preset)

        diag_single = bool(payload.get("diagnostic_single_uav", False))
        cfg.physics.num_uavs = 1 if diag_single else 4
        cfg.perception.allow_single_uav_diagnostic = diag_single

        if "bounds" in payload and isinstance(payload["bounds"], (list, tuple)) and len(payload["bounds"]) == 6:
            b = [float(v) for v in payload["bounds"]]
            cfg.airspace.x_min, cfg.airspace.x_max = b[0], b[1]
            cfg.airspace.y_min, cfg.airspace.y_max = b[2], b[3]
            cfg.airspace.z_min, cfg.airspace.z_max = b[4], b[5]

        if "obstacles" in payload and isinstance(payload["obstacles"], list):
            cfg.airspace.obstacles = payload["obstacles"]

        if "d_safe" in payload:
            cfg.physics.d_safe = float(payload["d_safe"])
        if "obstacle_margin" in payload:
            cfg.physics.obstacle_margin = float(payload["obstacle_margin"])
        if "v_max" in payload:
            cfg.physics.v_max = float(payload["v_max"])
        if "reach_tolerance" in payload:
            cfg.physics.reach_tolerance = float(payload["reach_tolerance"])
        if "deadband_radius" in payload:
            cfg.physics.deadband_radius = float(payload["deadband_radius"])
        else:
            cfg.physics.deadband_radius = cfg.physics.reach_tolerance
        if "enable_safety_filter" in payload:
            cfg.physics.enable_safety_filter = bool(payload["enable_safety_filter"])

        if "region_size" in payload:
            cfg.planner.region_size = max(10.0, float(payload["region_size"]))
        if "voxel_resolution" in payload:
            cfg.planner.voxel_resolution = max(2.0, min(15.0, float(payload["voxel_resolution"])))
        if "lookahead_dist" in payload:
            cfg.planner.lookahead_dist = float(payload["lookahead_dist"])
        if "decel_dist" in payload:
            cfg.planner.decel_dist = float(payload["decel_dist"])

        if "sensing_radius" in payload:
            cfg.perception.sensing_radius = max(5.0, float(payload["sensing_radius"]))
        if "residual_weight" in payload:
            cfg.perception.residual_weight = float(np.clip(float(payload["residual_weight"]), 0.0, 2.0))
        if "residual_max_ratio" in payload:
            cfg.perception.residual_max_ratio = float(np.clip(float(payload["residual_max_ratio"]), 0.0, 1.0))

        if "max_steps" in payload:
            cfg.mappo.episode_length = max(10, min(300, int(payload["max_steps"])))

        return cfg

    def _find_matching_checkpoint(
        self,
        planner: str,
        env: MultiUAVEnv,
        explicit_path: Optional[str],
    ) -> Tuple[Optional[str], Optional[Dict[str, Any]], Optional[str], Optional[str]]:
        """Resolves & validates checkpoint strictly.

        Returns:
            (checkpoint_path, ckpt_dict, error_status, error_message)
        """
        expected_algo = {
            "mappo_pure": "mappo",
            "astar_mappo": "mappo",
            "hpa_mappo": "mappo",
            "ippo": "ippo",
            "maddpg": "maddpg",
            "cppo": "cppo",
        }[planner]
        expected_variant = {
            "mappo_pure": "pure",
            "astar_mappo": "astar_residual",
            "hpa_mappo": "hpa_residual",
        }.get(planner)

        if explicit_path:
            if not os.path.exists(explicit_path):
                return None, None, "CHECKPOINT_NOT_LOADED", f"Checkpoint file not found: '{explicit_path}'."
            return explicit_path, None, None, None

        candidates = discover_nav_checkpoints(self.checkpoint_root)
        for item in candidates:
            if item.get("algorithm") != expected_algo:
                continue
            if item.get("num_uavs") != env.num_uavs:
                continue
            if expected_algo != "cppo" and item.get("obs_dim") != env.obs_dim:
                continue
            if expected_algo in ("mappo", "maddpg", "cppo") and item.get("state_dim") != env.state_dim:
                continue
            if expected_variant and item.get("policy_variant") != expected_variant:
                continue
            # Prefer best_model.pt over latest/ep checkpoints if available
            if os.path.basename(item["path"]) == "best_model.pt":
                return item["path"], item, None, None

        for item in candidates:
            if (
                item.get("algorithm") == expected_algo
                and item.get("num_uavs") == env.num_uavs
                and (expected_algo == "cppo" or item.get("obs_dim") == env.obs_dim)
                and (not expected_variant or item.get("policy_variant") == expected_variant)
            ):
                return item["path"], item, None, None

        return (
            None,
            None,
            "CHECKPOINT_NOT_LOADED",
            f"No compatible navigation-only checkpoint loaded for '{planner}' "
            f"(requires nav_only_v1, num_uavs={env.num_uavs}, obs_dim={env.obs_dim}). "
            f"Train one via `python train.py --algo {expected_algo} ...` or select a compatible checkpoint.",
        )

    @staticmethod
    def _validate_or_build_starts_goals(
        payload: Dict[str, Any],
        cfg: MasterConfig,
    ) -> Tuple[Optional[Dict[int, np.ndarray]], Optional[Dict[int, np.ndarray]], Optional[str]]:
        num_uavs = cfg.physics.num_uavs
        bounds = (
            cfg.airspace.x_min, cfg.airspace.x_max,
            cfg.airspace.y_min, cfg.airspace.y_max,
            cfg.airspace.z_min, cfg.airspace.z_max,
        )
        raw_starts = payload.get("starts")
        raw_goals = payload.get("goals")
        if not raw_starts or not raw_goals:
            return None, None, None

        if len(raw_starts) < num_uavs or len(raw_goals) < num_uavs:
            return None, None, f"Provided starts ({len(raw_starts)}) / goals ({len(raw_goals)}) fewer than num_uavs={num_uavs}."

        starts: Dict[int, np.ndarray] = {}
        goals: Dict[int, np.ndarray] = {}
        margin = cfg.physics.obstacle_margin
        for j in range(num_uavs):
            sp = np.asarray(raw_starts[j], dtype=np.float32)
            gp = np.asarray(raw_goals[j], dtype=np.float32)
            if not is_point_valid_3d(sp, cfg.airspace.obstacles, bounds=bounds, margin=margin):
                return None, None, f"UAV {j} start {sp.tolist()} is out of bounds or collides with an obstacle."
            if not is_point_valid_3d(gp, cfg.airspace.obstacles, bounds=bounds, margin=margin):
                return None, None, f"UAV {j} goal {gp.tolist()} is out of bounds or collides with an obstacle."
            starts[j] = sp
            goals[j] = gp

        for a in range(num_uavs):
            for b in range(a + 1, num_uavs):
                if float(np.linalg.norm(starts[a] - starts[b])) < cfg.physics.d_safe:
                    return None, None, f"UAV {a} and UAV {b} starts violate d_safe={cfg.physics.d_safe}m separation."
                if float(np.linalg.norm(goals[a] - goals[b])) < cfg.physics.d_safe:
                    return None, None, f"UAV {a} and UAV {b} goals violate d_safe={cfg.physics.d_safe}m separation."

        return starts, goals, None

    def get_world_state(self, preset: str = "benchmark", diagnostic_single_uav: bool = False) -> Dict[str, Any]:
        cfg = get_preset_config(preset)
        cfg.physics.num_uavs = 1 if diagnostic_single_uav else 4
        cfg.perception.allow_single_uav_diagnostic = bool(diagnostic_single_uav)
        starts, goals = _default_starts_goals(cfg, cfg.physics.num_uavs, seed=42)
        return {
            "preset": preset if preset in ENV_PRESETS else "benchmark",
            "mode": "single_uav_diagnostic" if diagnostic_single_uav else "multi_uav_4",
            "num_uavs": cfg.physics.num_uavs,
            "bounds": [
                cfg.airspace.x_min, cfg.airspace.x_max,
                cfg.airspace.y_min, cfg.airspace.y_max,
                cfg.airspace.z_min, cfg.airspace.z_max,
            ],
            "obstacles": cfg.airspace.obstacles,
            "starts": starts,
            "goals": goals,
            "params": {
                "region_size": cfg.planner.region_size,
                "voxel_resolution": cfg.planner.voxel_resolution,
                "sensing_radius": cfg.perception.sensing_radius,
                "residual_weight": cfg.perception.residual_weight,
                "residual_max_ratio": cfg.perception.residual_max_ratio,
                "d_safe": cfg.physics.d_safe,
                "obstacle_margin": cfg.physics.obstacle_margin,
                "v_max": cfg.physics.v_max,
                "reach_tolerance": cfg.physics.reach_tolerance,
                "max_steps": cfg.mappo.episode_length,
                "enable_safety_filter": cfg.physics.enable_safety_filter,
            },
            "checkpoints": discover_nav_checkpoints(self.checkpoint_root),
        }

    def simulate_mission(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Executes synchronized multi-UAV simulation and returns AeroPlan 3D contract JSON."""
        seed = int(payload.get("seed", 42))
        set_global_seeds(seed)
        planner = str(payload.get("planner", "hpa")).lower()
        cfg = self._build_cfg(payload)
        diag_single = bool(payload.get("diagnostic_single_uav", False))
        mode_str = "single_uav_diagnostic" if diag_single else "multi_uav_4"

        if planner not in CLASSICAL_PLANNERS and planner not in RL_PLANNERS:
            return self._error_response(
                "INVALID_CONFIGURATION",
                planner,
                mode_str,
                cfg,
                f"Unknown planner '{planner}'.",
            )

        starts_map, goals_map, sg_err = self._validate_or_build_starts_goals(payload, cfg)
        if sg_err:
            return self._error_response("INVALID_CONFIGURATION", planner, mode_str, cfg, sg_err)

        is_guided = planner in ("hpa", "astar", "hpa_mappo", "astar_mappo")
        if is_guided:
            ptype = "hpa" if planner in ("hpa", "hpa_mappo") else "astar"
            cfg.planner.planner_type = ptype
            res_w = 0.0 if planner in ("hpa", "astar") else cfg.perception.residual_weight
            env = AStarGuidedEnv(cfg=cfg, planner_type=ptype, residual_weight=res_w)
        else:
            env = MultiUAVEnv(cfg=cfg, has_path_context=False)

        t_plan0 = time.perf_counter()
        obs, state = env.reset(
            seed=seed,
            scenario_mode="default",
            start_positions=starts_map,
            goal_positions=goals_map,
        )
        reset_plan_ms = (time.perf_counter() - t_plan0) * 1000.0

        # Instantiate classical policy or strictly validate RL checkpoint
        controller: Any = None
        ckpt_path_used: Optional[str] = None
        if planner == "astar_orca":
            controller = AStarORCABaseline(env)
            controller.reset()
        elif planner == "rrt_star":
            controller = RRTStarBaseline(env)
            controller.reset(seed=seed)
        elif planner == "sapf":
            controller = SAPFBaseline(env)
            controller.reset()
        elif planner in RL_PLANNERS:
            explicit_ckpt = payload.get("checkpoint_path") or None
            ckpt_path, _, err_status, err_msg = self._find_matching_checkpoint(planner, env, explicit_ckpt)
            if err_status is not None:
                return self._error_response(err_status, planner, mode_str, cfg, err_msg or "Checkpoint unavailable.")

            try:
                device = DeviceManager.select_device("cpu")
                raw_ckpt = DeviceManager.safe_load_checkpoint(ckpt_path, device)
                h_dim = int(raw_ckpt.get("hidden_dim", 128))
                ch_dim = int(raw_ckpt.get("critic_hidden_dim", h_dim))
                act_scale = float(raw_ckpt.get("action_scale", 1.0))

                if planner in ("mappo_pure", "astar_mappo", "hpa_mappo"):
                    variant = {"mappo_pure": "pure", "astar_mappo": "astar_residual", "hpa_mappo": "hpa_residual"}[planner]
                    controller = MAPPOAgent(
                        obs_dim=env.obs_dim,
                        state_dim=env.state_dim,
                        num_uavs=env.num_uavs,
                        hidden_dim=h_dim,
                        critic_hidden_dim=ch_dim,
                        v_max=cfg.physics.v_max,
                        delta_t=cfg.physics.delta_t,
                        policy_variant=variant,
                        action_scale=act_scale,
                        has_path_context=(planner in ("astar_mappo", "hpa_mappo")),
                        sensing_radius=cfg.perception.sensing_radius,
                        planner_type=cfg.planner.planner_type if planner in ("astar_mappo", "hpa_mappo") else "none",
                        region_size=cfg.planner.region_size,
                        voxel_resolution=cfg.planner.voxel_resolution,
                        device="cpu",
                    )
                    controller.load_checkpoint(ckpt_path, actor_only=True, strict_variant=True)
                elif planner == "ippo":
                    controller = IPPOAgent(
                        obs_dim=env.obs_dim,
                        num_uavs=env.num_uavs,
                        hidden_dim=h_dim,
                        critic_hidden_dim=ch_dim,
                        v_max=cfg.physics.v_max,
                        delta_t=cfg.physics.delta_t,
                        device="cpu",
                    )
                    controller.load_checkpoint(ckpt_path, actor_only=True)
                elif planner == "maddpg":
                    controller = MADDPGAgent(
                        obs_dim=env.obs_dim,
                        state_dim=env.state_dim,
                        num_uavs=env.num_uavs,
                        hidden_dim=h_dim,
                        critic_hidden_dim=ch_dim,
                        v_max=cfg.physics.v_max,
                        delta_t=cfg.physics.delta_t,
                        device="cpu",
                    )
                    controller.load_checkpoint(ckpt_path, actor_only=True)
                elif planner == "cppo":
                    controller = CPPOAgent(
                        state_dim=env.state_dim,
                        num_uavs=env.num_uavs,
                        hidden_dim=h_dim,
                        critic_hidden_dim=ch_dim,
                        v_max=cfg.physics.v_max,
                        delta_t=cfg.physics.delta_t,
                        device="cpu",
                    )
                    controller.load_checkpoint(ckpt_path, actor_only=True)
                ckpt_path_used = ckpt_path
            except IncompatibleCheckpointError as exc:
                return self._error_response("INCOMPATIBLE_CHECKPOINT", planner, mode_str, cfg, str(exc))
            except Exception as exc:
                return self._error_response("INCOMPATIBLE_CHECKPOINT", planner, mode_str, cfg, f"Failed loading checkpoint: {exc}")

        norm_obs = normalize_obstacles(env.active_obstacles)
        num_uavs = env.num_uavs
        trajectories: Dict[int, List[List[float]]] = {
            j: [[round(float(x), 3) for x in env.positions[j]]] for j in range(num_uavs)
        }
        min_clear_per_uav: Dict[int, float] = {
            j: float(compute_min_obstacle_clearance_3d(env.positions[j], norm_obs, margin=0.0, default_if_empty=50.0))
            for j in range(num_uavs)
        }

        # Check planning failure upfront for global planners
        if is_guided and not any(env.path_valid.values()):
            return self._finalize_payload(
                status="NO_PATH_FOUND",
                planner=planner,
                mode_str=mode_str,
                cfg=cfg,
                env=env,
                trajectories=trajectories,
                min_clear_per_uav=min_clear_per_uav,
                steps_timeline=[],
                inf_times_ms=[],
                ep_obs_cols=0,
                ep_peer_cols=0,
                min_peer_sep=100.0,
                rrt_planner=None,
                reset_plan_ms=reset_plan_ms,
                ckpt_path_used=ckpt_path_used,
                last_info={},
            )

        steps_timeline: List[Dict[str, Any]] = []
        inf_times_ms: List[float] = []
        ep_obs_cols = 0
        ep_peer_cols = 0
        min_peer_sep = 100.0
        last_info: Dict[str, Any] = {}

        # Step 0 snapshot
        steps_timeline.append(
            self._build_step_snapshot(
                step_num=0,
                env=env,
                norm_obs=norm_obs,
                planner=planner,
                info={},
                controller=controller,
            )
        )

        for step_idx in range(env.episode_length):
            t_inf0 = time.perf_counter()
            if planner in ("hpa", "astar"):
                actions = {j: np.zeros(3, dtype=np.float32) for j in range(num_uavs)}
            elif planner in ("astar_orca", "rrt_star", "sapf"):
                actions = controller.select_actions(obs)
            elif planner == "cppo":
                actions, _, _ = controller.select_actions(state, deterministic=True)
            elif planner == "maddpg":
                actions = controller.select_actions(obs, deterministic=True)
            else:
                actions, _ = controller.select_actions(obs, deterministic=True)
            inf_ms = (time.perf_counter() - t_inf0) * 1000.0
            inf_times_ms.append(inf_ms)

            obs, state, _, done, last_info = env.step(actions)
            ep_obs_cols += int(last_info.get("actual_obstacle_collisions", 0))
            ep_peer_cols += int(last_info.get("actual_peer_collisions", 0))
            min_peer_sep = min(min_peer_sep, float(last_info.get("min_inter_uav_separation", 100.0)))

            for j in range(num_uavs):
                trajectories[j].append([round(float(x), 3) for x in env.positions[j]])
                c_j = float(compute_min_obstacle_clearance_3d(env.positions[j], norm_obs, margin=0.0, default_if_empty=50.0))
                min_clear_per_uav[j] = min(min_clear_per_uav[j], c_j)

            steps_timeline.append(
                self._build_step_snapshot(
                    step_num=step_idx + 1,
                    env=env,
                    norm_obs=norm_obs,
                    planner=planner,
                    info=last_info,
                    controller=controller,
                )
            )
            if done:
                break

        # Honest status classification (NEVER report PATH_FOUND as final success)
        fleet_ok = bool(last_info.get("fleet_mission_success", False))
        any_arrived = any(last_info.get("final_arrived", {}).values()) if last_info else False
        if env.episode_actual_collisions > 0:
            final_status = "COLLISION"
        elif fleet_ok:
            final_status = "GOAL_REACHED"
        elif is_guided and all(env.tracker_statuses.get(j) == "NO_PATH_FOUND" for j in range(num_uavs)):
            final_status = "NO_PATH_FOUND"
        elif any_arrived:
            final_status = "PARTIAL_ARRIVAL"
        else:
            stalled_any = is_guided and any(env.tracker_statuses.get(j) == "CONTROLLER_STALLED" for j in range(num_uavs))
            final_status = "STALLED" if stalled_any else "TIMEOUT"

        return self._finalize_payload(
            status=final_status,
            planner=planner,
            mode_str=mode_str,
            cfg=cfg,
            env=env,
            trajectories=trajectories,
            min_clear_per_uav=min_clear_per_uav,
            steps_timeline=steps_timeline,
            inf_times_ms=inf_times_ms,
            ep_obs_cols=ep_obs_cols,
            ep_peer_cols=ep_peer_cols,
            min_peer_sep=min_peer_sep,
            rrt_planner=controller if planner == "rrt_star" else None,
            reset_plan_ms=reset_plan_ms,
            ckpt_path_used=ckpt_path_used,
            last_info=last_info,
        )

    def _build_step_snapshot(
        self,
        step_num: int,
        env: MultiUAVEnv,
        norm_obs: Tuple[Any, ...],
        planner: str,
        info: Dict[str, Any],
        controller: Any = None,
    ) -> Dict[str, Any]:
        is_guided = isinstance(env, AStarGuidedEnv)
        sens_r = float(env.cfg.perception.sensing_radius)
        uav_states: List[Dict[str, Any]] = []
        reg_size = float(env.cfg.planner.region_size)

        ref_disps = info.get("reference_disps", {})
        corr_disps = info.get("learned_corrections", {})
        wcorr_disps = info.get("weighted_corrections", {})
        exec_disps = info.get("executed_disps", {})
        devs = info.get("path_deviations", {})
        active_wps = info.get("active_waypoints", {})
        trk_stats = info.get("tracker_statuses", {})

        for j in range(env.num_uavs):
            pos = env.positions[j]
            vel = env.velocities[j]
            goal = env.stations[j]
            c_j = float(compute_min_obstacle_clearance_3d(pos, norm_obs, margin=0.0, default_if_empty=50.0))

            nearby_obs = 0
            for obs in norm_obs:
                d_s = compute_min_obstacle_clearance_3d(pos, (obs,), margin=0.0, default_if_empty=50.0)
                if d_s <= sens_r:
                    nearby_obs += 1

            visible_peers: List[int] = []
            min_peer = 100.0
            for k in range(env.num_uavs):
                if k == j:
                    continue
                d_jk = float(np.linalg.norm(pos - env.positions[k]))
                if d_jk < min_peer:
                    min_peer = d_jk
                if d_jk <= sens_r:
                    visible_peers.append(k)

            active_wp_pos = None
            if is_guided and env.path_valid.get(j, False) and env.global_paths.get(j):
                widx = min(int(active_wps.get(j, env.active_wp_indices.get(j, 0))), len(env.global_paths[j]) - 1)
                active_wp_pos = [round(float(x), 3) for x in env.global_paths[j][widx]]

            reg_id = [
                int(math.floor((float(pos[0]) - env.bounds[0]) / max(1.0, reg_size))),
                int(math.floor((float(pos[1]) - env.bounds[2]) / max(1.0, reg_size))),
                int(math.floor((float(pos[2]) - env.bounds[4]) / max(1.0, reg_size))),
            ]

            ref_v = ref_disps.get(j, env.reference_disps.get(j, np.zeros(3)) if is_guided else np.zeros(3))
            lcorr_v = corr_disps.get(j, np.zeros(3))
            wcorr_v = wcorr_disps.get(j, np.zeros(3))
            ex_v = exec_disps.get(j, vel * env.cfg.physics.delta_t)

            uav_states.append({
                "id": j,
                "pos": [round(float(pos[0]), 3), round(float(pos[1]), 3), round(float(pos[2]), 3)],
                "vel": [round(float(vel[0]), 3), round(float(vel[1]), 3), round(float(vel[2]), 3)],
                "speed": round(float(np.linalg.norm(vel)), 2),
                "dist_to_goal": round(float(np.linalg.norm(pos - goal)), 2),
                "min_clearance": round(c_j, 2),
                "min_peer_sep": round(min_peer, 2),
                "arrived": bool(env.arrived_flags.get(j, False)),
                "collided": bool(env.collided_uavs.get(j, False)),
                "safety_intervened": bool(info.get("safety_interventions", 0) > 0),
                "path_deviation": round(float(devs.get(j, 0.0)), 2),
                "active_waypoint": active_wp_pos,
                "reference_vector": [round(float(ref_v[0]), 3), round(float(ref_v[1]), 3), round(float(ref_v[2]), 3)],
                "learned_correction_vector": [round(float(lcorr_v[0]), 3), round(float(lcorr_v[1]), 3), round(float(lcorr_v[2]), 3)],
                "weighted_correction_vector": [round(float(wcorr_v[0]), 3), round(float(wcorr_v[1]), 3), round(float(wcorr_v[2]), 3)],
                "executed_vector": [round(float(ex_v[0]), 3), round(float(ex_v[1]), 3), round(float(ex_v[2]), 3)],
                "nearby_obstacles_count": nearby_obs,
                "visible_peers": visible_peers,
                "region_id": reg_id,
                "tracker_status": trk_stats.get(j, "ACTIVE"),
            })

        return {"step": step_num, "uav_states": uav_states}

    def _finalize_payload(
        self,
        status: str,
        planner: str,
        mode_str: str,
        cfg: MasterConfig,
        env: MultiUAVEnv,
        trajectories: Dict[int, List[List[float]]],
        min_clear_per_uav: Dict[int, float],
        steps_timeline: List[Dict[str, Any]],
        inf_times_ms: List[float],
        ep_obs_cols: int,
        ep_peer_cols: int,
        min_peer_sep: float,
        rrt_planner: Optional[RRTStarBaseline],
        reset_plan_ms: float,
        ckpt_path_used: Optional[str],
        last_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        is_guided = isinstance(env, AStarGuidedEnv)
        hpa_boxes_lookup = getattr(getattr(env, "planner", None), "region_boxes", {}) if is_guided else {}

        uavs_out: List[Dict[str, Any]] = []
        total_plan_ms = 0.0
        total_planned_len = 0.0

        for j in range(env.num_uavs):
            if is_guided:
                g_path = [[round(float(x), 3) for x in p] for p in env.global_paths.get(j, [])]
                abs_path = [[round(float(x), 3) for x in p] for p in env.abstract_paths.get(j, [])]
                portals = [[round(float(x), 3) for x in p] for p in env.portals_used.get(j, [])]
                reg_route = [list(r) for r in env.region_routes.get(j, [])]
                reg_boxes = [list(hpa_boxes_lookup[tuple(r)]) for r in reg_route if tuple(r) in hpa_boxes_lookup]
                plan_len = float(env.planned_path_lengths.get(j, 0.0))
                p_ms = float(env.planning_times_ms.get(j, 0.0))
                abs_exp = int(env.abstract_expansions.get(j, 0))
                fine_exp = int(env.fine_expansions.get(j, 0))
                fb = bool(env.planning_fallbacks.get(j, False))
                replan_c = int(env.replanning_counts.get(j, 0))
            elif rrt_planner is not None:
                raw_p = rrt_planner.cached_paths.get(j) or []
                g_path = [[round(float(x), 3) for x in p] for p in raw_p]
                abs_path, portals, reg_route, reg_boxes = [], [], [], []
                plan_len = float(sum(np.linalg.norm(b - a) for a, b in zip(raw_p, raw_p[1:]))) if len(raw_p) >= 2 else 0.0
                p_ms = float(rrt_planner.planning_times.get(j, 0.0))
                abs_exp = 0
                fine_exp = int(rrt_planner.node_expansions.get(j, 0))
                fb = False
                replan_c = int(rrt_planner.replanning_counts.get(j, 0))
            else:
                g_path, abs_path, portals, reg_route, reg_boxes = [], [], [], [], []
                plan_len, p_ms, abs_exp, fine_exp, fb, replan_c = 0.0, 0.0, 0, 0, False, 0

            total_plan_ms += p_ms
            total_planned_len += plan_len
            exec_len = float(env.total_path_length.get(j, 0.0))

            uavs_out.append({
                "id": j,
                "name": f"UAV-{j}",
                "color": UAV_COLORS[j % len(UAV_COLORS)],
                "start": [round(float(x), 3) for x in env.start_positions[j]],
                "goal": [round(float(x), 3) for x in env.stations[j]],
                "global_path": g_path,
                "abstract_path": abs_path,
                "portals_used": portals,
                "region_route": reg_route,
                "region_boxes": reg_boxes,
                "trajectory": trajectories[j],
                "planned_path_length": round(plan_len, 2),
                "executed_path_length": round(exec_len, 2),
                "planning_time_ms": round(p_ms, 2),
                "abstract_expansions": abs_exp,
                "fine_expansions": fine_exp,
                "used_fallback": fb,
                "arrived": bool(env.arrived_flags.get(j, False)),
                "arrival_step": env.first_arrival_steps.get(j),
                "collided": bool(env.collided_uavs.get(j, False)),
                "energy_j": round(float(env.cumulative_prop_energy.get(j, 0.0)), 2),
                "min_clearance": round(min_clear_per_uav.get(j, 50.0), 2),
                "replanning_count": replan_c,
            })

        total_exec_len = float(sum(env.total_path_length.values()))
        total_energy_j = float(sum(env.cumulative_prop_energy.values()))
        min_obs_clear = min(min_clear_per_uav.values(), default=50.0)
        eff_res_w = float(env.residual_weight) if is_guided else (1.0 if planner in RL_PLANNERS else 0.0)

        return {
            "status": status,
            "error": None,
            "world": {
                "bounds": [
                    cfg.airspace.x_min, cfg.airspace.x_max,
                    cfg.airspace.y_min, cfg.airspace.y_max,
                    cfg.airspace.z_min, cfg.airspace.z_max,
                ],
                "obstacles": env.active_obstacles,
                "region_size": cfg.planner.region_size,
                "voxel_resolution": cfg.planner.voxel_resolution,
                "sensing_radius": cfg.perception.sensing_radius,
                "d_safe": cfg.physics.d_safe,
                "obstacle_margin": cfg.physics.obstacle_margin,
                "reach_tolerance": cfg.physics.reach_tolerance,
            },
            "fleet": {
                "status": status,
                "planner": planner,
                "planner_label": PLANNER_LABELS.get(planner, planner),
                "mode": mode_str,
                "num_uavs": env.num_uavs,
                "fleet_mission_success": bool(last_info.get("fleet_mission_success", False)),
                "arrival_rate_pct": round(float(last_info.get("final_arrival_rate", 0.0)), 1),
                "actual_collisions": int(env.episode_actual_collisions),
                "actual_obstacle_collisions": int(ep_obs_cols),
                "actual_peer_collisions": int(ep_peer_cols),
                "proposed_collisions": int(env.episode_proposed_collisions),
                "safety_interventions": int(env.episode_interventions),
                "min_obstacle_clearance_m": round(min_obs_clear, 2),
                "min_inter_uav_separation_m": round(min_peer_sep, 2),
                "total_planned_length_m": round(total_planned_len, 2),
                "total_executed_length_m": round(total_exec_len, 2),
                "total_energy_j": round(total_energy_j, 2),
                "total_planning_time_ms": round(total_plan_ms if total_plan_ms > 0 else reset_plan_ms, 2),
                "mean_inference_time_ms": round(float(np.mean(inf_times_ms)) if inf_times_ms else 0.0, 3),
                "steps_count": int(env.current_step),
                "checkpoint_loaded": bool(ckpt_path_used is not None),
                "checkpoint_path": ckpt_path_used,
                "effective_residual_weight": eff_res_w,
            },
            "uavs": uavs_out,
            "steps_timeline": steps_timeline,
        }

    @staticmethod
    def _error_response(
        status: str,
        planner: str,
        mode_str: str,
        cfg: MasterConfig,
        message: str,
    ) -> Dict[str, Any]:
        return {
            "status": status,
            "error": message,
            "world": {
                "bounds": [
                    cfg.airspace.x_min, cfg.airspace.x_max,
                    cfg.airspace.y_min, cfg.airspace.y_max,
                    cfg.airspace.z_min, cfg.airspace.z_max,
                ],
                "obstacles": cfg.airspace.obstacles,
                "region_size": cfg.planner.region_size,
                "voxel_resolution": cfg.planner.voxel_resolution,
                "sensing_radius": cfg.perception.sensing_radius,
                "d_safe": cfg.physics.d_safe,
                "obstacle_margin": cfg.physics.obstacle_margin,
                "reach_tolerance": cfg.physics.reach_tolerance,
            },
            "fleet": {
                "status": status,
                "planner": planner,
                "planner_label": PLANNER_LABELS.get(planner, planner),
                "mode": mode_str,
                "num_uavs": cfg.physics.num_uavs,
                "fleet_mission_success": False,
                "arrival_rate_pct": 0.0,
                "actual_collisions": 0,
                "actual_obstacle_collisions": 0,
                "actual_peer_collisions": 0,
                "proposed_collisions": 0,
                "safety_interventions": 0,
                "min_obstacle_clearance_m": 0.0,
                "min_inter_uav_separation_m": 0.0,
                "total_planned_length_m": 0.0,
                "total_executed_length_m": 0.0,
                "total_energy_j": 0.0,
                "total_planning_time_ms": 0.0,
                "mean_inference_time_ms": 0.0,
                "steps_count": 0,
                "checkpoint_loaded": False,
                "checkpoint_path": None,
                "effective_residual_weight": 0.0,
                "error": message,
            },
            "uavs": [],
            "steps_timeline": [],
        }
