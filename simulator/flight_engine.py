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
import hashlib
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


def _file_sha256(path: Optional[str]) -> Optional[str]:
    if not path or not os.path.exists(str(path)):
        return None
    h = hashlib.sha256()
    with open(str(path), "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

from config import ENV_PRESETS, MasterConfig, get_preset_config
from env import AStarGuidedEnv, MultiUAVEnv
from env.geometry import (
    compute_min_obstacle_clearance_3d,
    is_point_valid_3d,
    nearest_and_sensed_obstacles_3d,
    normalize_obstacles,
)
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


UAV_COLORS = [
    "#0284c7", "#8b5cf6", "#f59e0b", "#10b981",
    "#ef4444", "#06b6d4", "#ec4899", "#84cc16",
    "#f97316", "#6366f1", "#14b8a6", "#a855f7",
]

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


_CHECKPOINT_SCAN_CACHE: Dict[str, Tuple[Tuple[Tuple[str, float, int], ...], List[Dict[str, Any]]]] = {}


def discover_nav_checkpoints(search_root: str = "results/nav_only/checkpoints") -> List[Dict[str, Any]]:
    """Lists compatible `nav_only_v1` checkpoints on disk with mtime-validated caching."""
    roots: List[str] = []
    if search_root == "results/nav_only/checkpoints":
        if os.path.isdir(search_root):
            roots.append(search_root)
        if os.path.isdir("results"):
            for cand in sorted(glob.glob(os.path.join("results", "*", "checkpoints"))):
                norm_c = cand.replace("\\", "/")
                if norm_c not in roots and os.path.isdir(norm_c):
                    roots.append(norm_c)
    elif os.path.isdir(search_root):
        roots.append(search_root)

    if not roots:
        return []

    paths_seen = set()
    paths: List[str] = []
    for root in roots:
        for p in sorted(glob.glob(os.path.join(root, "**", "*.pt"), recursive=True)):
            np_path = os.path.abspath(p)
            if np_path not in paths_seen:
                paths_seen.add(np_path)
                paths.append(p)

    sig_items: List[Tuple[str, float, int]] = []
    for p in paths:
        try:
            st = os.stat(p)
            sig_items.append((p, float(st.st_mtime), int(st.st_size)))
        except OSError:
            continue
    sig = (tuple(roots), tuple(sig_items))
    cached = _CHECKPOINT_SCAN_CACHE.get(search_root)
    if cached is not None and cached[0] == sig:
        return [dict(item) for item in cached[1]]

    found: List[Dict[str, Any]] = []
    device = DeviceManager.select_device("cpu")
    for pt_path in paths:
        try:
            ckpt = DeviceManager.safe_load_checkpoint(pt_path, device)
            if isinstance(ckpt, dict) and ckpt.get("schema_version") == "nav_only_v1":
                root_used = next((r for r in roots if os.path.abspath(pt_path).startswith(os.path.abspath(r))), roots[0])
                rel = os.path.relpath(pt_path, root_used).replace("\\", "/")
                prefix = os.path.basename(os.path.dirname(root_used)) if root_used != "results/nav_only/checkpoints" else ""
                name = f"{prefix}/{rel}" if prefix else rel
                em = ckpt.get("extra_metadata") if isinstance(ckpt.get("extra_metadata"), dict) else {}
                ep_val = em.get("episode")
                ep_int = int(ep_val) if ep_val is not None else None
                is_smoke = ("smoke" in name.lower()) or (ep_int is not None and ep_int <= 20)
                found.append({
                    "path": pt_path.replace("\\", "/"),
                    "name": name,
                    "algorithm": ckpt.get("algorithm"),
                    "policy_variant": ckpt.get("policy_variant"),
                    "obs_dim": ckpt.get("obs_dim"),
                    "state_dim": ckpt.get("state_dim"),
                    "num_uavs": ckpt.get("num_uavs"),
                    "hidden_dim": ckpt.get("hidden_dim"),
                    "critic_hidden_dim": ckpt.get("critic_hidden_dim"),
                    "bounded_gaussian": ckpt.get("bounded_gaussian", False),
                    "use_layer_norm": ckpt.get("use_layer_norm", True),
                    "has_path_context": ckpt.get("has_path_context"),
                    "planner_type": ckpt.get("planner_type", "none"),
                    "sensing_radius": float(ckpt.get("sensing_radius", 25.0)) if ckpt.get("sensing_radius") is not None else None,
                    "d_safe": float(ckpt.get("d_safe", 5.0)) if ckpt.get("d_safe") is not None else None,
                    "reach_tolerance": float(ckpt.get("reach_tolerance", 2.0)) if ckpt.get("reach_tolerance") is not None else None,
                    "train_episodes": ep_int,
                    "best_val_success_rate": em.get("best_val_success_rate", em.get("val_fleet_success")),
                    "is_smoke": bool(is_smoke),
                })
        except Exception:
            continue
    found.sort(key=lambda x: (bool(x.get("is_smoke")), 0 if os.path.basename(x["path"]) == "best_model.pt" else 1, -(x.get("train_episodes") or 0), x["name"]))
    _CHECKPOINT_SCAN_CACHE[search_root] = (sig, found)
    return [dict(item) for item in found]


def _default_starts_goals(
    cfg: MasterConfig,
    num_uavs: int,
    seed: int = 42,
    scenario_mode: str = "default",
) -> Tuple[List[List[float]], List[List[float]]]:
    """Computes validated obstacle-free default start and goal lists for `num_uavs`."""
    env = MultiUAVEnv(cfg=cfg, has_path_context=False, lightweight_telemetry=True, build_state=False)
    env.reset(seed=seed, scenario_mode=scenario_mode)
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
        req_uavs = int(payload.get("num_uavs", 4) or 4)
        cfg.physics.num_uavs = 1 if diag_single else max(2, min(12, req_uavs))
        cfg.perception.allow_single_uav_diagnostic = diag_single

        if "bounds" in payload and isinstance(payload["bounds"], (list, tuple)) and len(payload["bounds"]) == 6:
            b = [float(v) for v in payload["bounds"]]
            cfg.airspace.x_min, cfg.airspace.x_max = b[0], b[1]
            cfg.airspace.y_min, cfg.airspace.y_max = b[2], b[3]
            cfg.airspace.z_min, cfg.airspace.z_max = b[4], b[5]

        if "obstacles" in payload and isinstance(payload["obstacles"], list):
            active_obs = [
                o for o in payload["obstacles"]
                if not (isinstance(o, dict) and o.get("enabled") is False)
            ]
            cfg.airspace.obstacles = active_obs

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

        # Strict checkpoint selection preferring non-smoke best_model.pt matching num_uavs & dims
        candidates = discover_nav_checkpoints(self.checkpoint_root)
        compatible: List[Dict[str, Any]] = []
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
            compatible.append(item)

        if compatible:
            compatible.sort(
                key=lambda x: (
                    bool(x.get("is_smoke")),
                    0 if os.path.basename(x["path"]) == "best_model.pt" else 1,
                    -(x.get("train_episodes") or 0),
                )
            )
            chosen = compatible[0]
            return chosen["path"], chosen, None, None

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

    def get_model_status(self) -> Dict[str, Any]:
        """Reports strict `nav_only_v1` checkpoint availability per RL planner and fleet size."""
        from env.observation_builder import NavigationObservationSpec

        candidates = discover_nav_checkpoints(self.checkpoint_root)
        spec_map = {
            "hpa_mappo": ("mappo", "hpa_residual", True),
            "astar_mappo": ("mappo", "astar_residual", True),
            "mappo_pure": ("mappo", "pure", False),
            "ippo": ("ippo", None, False),
            "maddpg": ("maddpg", None, False),
            "cppo": ("cppo", None, False),
        }
        planners_status: Dict[str, Any] = {}
        for p_id, (algo, variant, has_ctx) in spec_map.items():
            ready_by_uav: Dict[str, bool] = {}
            matched_all: List[Dict[str, Any]] = []
            for nu in (4, 8, 12):
                obs_spec = NavigationObservationSpec(num_uavs=nu, has_path_context=has_ctx)
                obs_d = obs_spec.obs_dim
                state_d = obs_spec.critic_state_dim
                matched_nu = [
                    c for c in candidates
                    if c.get("algorithm") == algo
                    and c.get("num_uavs") == nu
                    and (algo == "cppo" or c.get("obs_dim") == obs_d)
                    and (algo == "ippo" or c.get("state_dim") == state_d)
                    and (variant is None or c.get("policy_variant") == variant)
                ]
                ready_by_uav[str(nu)] = len(matched_nu) > 0
                matched_all.extend(matched_nu)
            planners_status[p_id] = {
                "ready_4uav": ready_by_uav["4"],
                "ready_by_uav": ready_by_uav,
                "expected_algorithm": algo,
                "expected_variant": variant,
                "checkpoints": matched_all,
            }
        return {"planners": planners_status, "checkpoints": candidates}

    def generate_random_endpoints(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Generates obstacle-free, peer-separated cooperative/randomized starts & goals."""
        cfg = self._build_cfg(payload)
        seed_val = int(payload.get("seed", 42) if payload.get("seed") is not None else 42)
        sc_mode = str(payload.get("scenario_mode", "randomized") or "randomized").lower().strip()
        num_uavs = cfg.physics.num_uavs
        mode_str = "single_uav_diagnostic" if num_uavs == 1 else f"multi_uav_{num_uavs}"
        try:
            env = MultiUAVEnv(cfg=cfg, has_path_context=False, lightweight_telemetry=True, build_state=False)
            env.reset(seed=seed_val, scenario_mode=sc_mode)
            starts = [[round(float(x), 1) for x in env.positions[j]] for j in range(num_uavs)]
            goals = [[round(float(x), 1) for x in env.stations[j]] for j in range(num_uavs)]
            return {
                "mode": mode_str,
                "num_uavs": num_uavs,
                "scenario_mode": sc_mode,
                "starts": starts,
                "goals": goals,
                "source": starts[0],
                "target": goals[0],
            }
        except Exception:
            rng = np.random.default_rng(seed_val)
            bounds = (
                cfg.airspace.x_min, cfg.airspace.x_max,
                cfg.airspace.y_min, cfg.airspace.y_max,
                cfg.airspace.z_min, cfg.airspace.z_max,
            )
            margin = cfg.physics.obstacle_margin
            min_sep = max(cfg.physics.d_safe + 2.0, 10.0)
            x_lo, x_hi = bounds[0] + 10.0, bounds[1] - 10.0
            y_lo, y_hi = bounds[2] + 10.0, bounds[3] - 10.0
            z_lo, z_hi = max(bounds[4] + 6.0, 15.0), min(bounds[5] - 12.0, 65.0)
            starts_fb: List[List[float]] = []
            goals_fb: List[List[float]] = []
            for j in range(num_uavs):
                sp_best = gp_best = None
                for _ in range(400):
                    cand_s = np.array([rng.uniform(x_lo, x_hi), rng.uniform(y_lo, y_hi), rng.uniform(z_lo, z_hi)], dtype=np.float32)
                    if is_point_valid_3d(cand_s, cfg.airspace.obstacles, bounds=bounds, margin=margin) and not any(float(np.linalg.norm(cand_s - np.asarray(p))) < min_sep for p in starts_fb):
                        sp_best = cand_s
                        break
                if sp_best is None:
                    return {"error": f"Could not sample valid start for UAV {j}.", "starts": [], "goals": []}
                for _ in range(400):
                    cand_g = np.array([rng.uniform(x_lo, x_hi), rng.uniform(y_lo, y_hi), rng.uniform(z_lo, z_hi)], dtype=np.float32)
                    if is_point_valid_3d(cand_g, cfg.airspace.obstacles, bounds=bounds, margin=margin) and float(np.linalg.norm(cand_g - sp_best)) >= 40.0 and not any(float(np.linalg.norm(cand_g - np.asarray(p))) < min_sep for p in goals_fb):
                        gp_best = cand_g
                        break
                if gp_best is None:
                    return {"error": f"Could not sample valid goal for UAV {j}.", "starts": [], "goals": []}
                starts_fb.append([round(float(x), 1) for x in sp_best])
                goals_fb.append([round(float(x), 1) for x in gp_best])
            return {"mode": mode_str, "num_uavs": num_uavs, "scenario_mode": sc_mode, "starts": starts_fb, "goals": goals_fb, "source": starts_fb[0], "target": goals_fb[0]}

    def get_world_state(
        self,
        preset: str = "benchmark",
        diagnostic_single_uav: bool = False,
        scenario_mode: str = "default",
        num_uavs: int = 4,
        seed: int = 42,
    ) -> Dict[str, Any]:
        cfg = get_preset_config(preset)
        n_uavs = 1 if diagnostic_single_uav else max(2, min(12, int(num_uavs)))
        cfg.physics.num_uavs = n_uavs
        cfg.perception.allow_single_uav_diagnostic = bool(diagnostic_single_uav)
        sc_mode = str(scenario_mode or "default").lower().strip()
        starts, goals = _default_starts_goals(cfg, n_uavs, seed=int(seed), scenario_mode=sc_mode)
        return {
            "preset": preset if preset in ENV_PRESETS else "benchmark",
            "scenario_mode": sc_mode,
            "seed": int(seed),
            "mode": "single_uav_diagnostic" if diagnostic_single_uav else f"multi_uav_{n_uavs}",
            "num_uavs": n_uavs,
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
        mode_str = "single_uav_diagnostic" if diag_single else f"multi_uav_{cfg.physics.num_uavs}"
        sc_mode = str(payload.get("scenario_mode", "default")).lower().strip()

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
            env = AStarGuidedEnv(
                cfg=cfg,
                planner_type=ptype,
                residual_weight=res_w,
                build_state=(planner == "cppo"),
                defer_initial_plan=True,
            )
        else:
            env = MultiUAVEnv(cfg=cfg, has_path_context=False, build_state=(planner == "cppo"))

        t_plan0 = time.perf_counter()
        obs, state = env.reset(
            seed=seed,
            scenario_mode=sc_mode,
            start_positions=starts_map,
            goal_positions=goals_map,
        )
        reset_plan_ms = (time.perf_counter() - t_plan0) * 1000.0

        # Instantiate classical policy or strictly validate RL checkpoint
        controller: Any = None
        ckpt_path_used: Optional[str] = None
        ckpt_meta_info: Dict[str, Any] = {}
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
                em = raw_ckpt.get("extra_metadata") if isinstance(raw_ckpt.get("extra_metadata"), dict) else {}
                ep_val = em.get("episode")
                ep_int = int(ep_val) if ep_val is not None else None
                ckpt_meta_info = {
                    "episodes": ep_int,
                    "best_val_success_rate": em.get("best_val_success_rate"),
                    "checkpoint_sha256": _file_sha256(ckpt_path),
                    "is_smoke": ("smoke" in os.path.basename(ckpt_path).lower() or "smoke" in ckpt_path.lower() or (ep_int is not None and ep_int <= 20)),
                }

                if planner in ("mappo_pure", "astar_mappo", "hpa_mappo"):
                    variant = {"mappo_pure": "pure", "astar_mappo": "astar_residual", "hpa_mappo": "hpa_residual"}[planner]
                    act_scale = float(cfg.perception.residual_max_ratio) if planner in ("astar_mappo", "hpa_mappo") else 1.0
                    controller = MAPPOAgent(
                        obs_dim=env.obs_dim,
                        state_dim=env.state_dim,
                        num_uavs=env.num_uavs,
                        hidden_dim=h_dim,
                        critic_hidden_dim=ch_dim,
                        v_max=cfg.physics.v_max,
                        delta_t=cfg.physics.delta_t,
                        d_safe=cfg.physics.d_safe,
                        reach_tolerance=cfg.physics.reach_tolerance,
                        policy_variant=variant,
                        action_scale=act_scale,
                        has_path_context=(planner in ("astar_mappo", "hpa_mappo")),
                        sensing_radius=cfg.perception.sensing_radius,
                        planner_type=cfg.planner.planner_type if planner in ("astar_mappo", "hpa_mappo") else "none",
                        region_size=cfg.planner.region_size,
                        voxel_resolution=cfg.planner.voxel_resolution,
                        bounded_gaussian=bool(raw_ckpt.get("bounded_gaussian", False)),
                        use_layer_norm=bool(raw_ckpt.get("use_layer_norm", False)),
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
                        d_safe=cfg.physics.d_safe,
                        reach_tolerance=cfg.physics.reach_tolerance,
                        sensing_radius=cfg.perception.sensing_radius,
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
                        d_safe=cfg.physics.d_safe,
                        reach_tolerance=cfg.physics.reach_tolerance,
                        sensing_radius=cfg.perception.sensing_radius,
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
                        d_safe=cfg.physics.d_safe,
                        reach_tolerance=cfg.physics.reach_tolerance,
                        sensing_radius=cfg.perception.sensing_radius,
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
                per_uav_interv_counts={j: 0 for j in range(num_uavs)},
                steps_timeline=[],
                inf_times_ms=[],
                ep_obs_cols=0,
                ep_peer_cols=0,
                min_peer_sep=float("inf"),
                rrt_planner=None,
                reset_plan_ms=reset_plan_ms,
                ckpt_path_used=ckpt_path_used,
                ckpt_meta_info=ckpt_meta_info,
                last_info={},
                controller_class=controller.__class__.__name__ if controller is not None else f"{env.planner_type.upper()}PurePursuit",
            )

        # Compute nominal spatiotemporal difficulty & predicted conflict centers (policy-independent)
        nom_paths = env.global_paths if is_guided else None
        diff_stats = env.assess_nominal_interaction_difficulty(
            paths=nom_paths, grid_res=max(8.0, float(cfg.planner.voxel_resolution))
        ) if env.num_uavs >= 2 else {
            "interaction_difficulty": "low",
            "nominal_paths_valid": True,
            "failed_uavs": [],
            "predicted_conflicting_pairs": 0,
            "predicted_min_inter_uav_dist_m": None,
            "predicted_safety_violations": 0,
            "predicted_time_to_cpa_s": 0.0,
            "predicted_shared_regions": 0,
            "predicted_peer_sensing_pct": 0.0,
            "predicted_simultaneous_conflict_uavs": 0,
        }
        predicted_conflicts = self._extract_predicted_conflicts(env, nom_paths)

        steps_timeline: List[Dict[str, Any]] = []
        inf_times_ms: List[float] = []
        step_latencies_ms: List[float] = []
        sf_times_ms: List[float] = []
        ep_obs_cols = 0
        ep_peer_cols = 0
        ep_max_speed = 0.0
        ep_max_accel = 0.0
        min_peer_sep = float("inf")
        per_uav_interv_counts: Dict[int, int] = {j: 0 for j in range(num_uavs)}
        last_info: Dict[str, Any] = {}

        # Step 0 snapshot
        steps_timeline.append(
            self._build_step_snapshot(
                step_num=0,
                env=env,
                norm_obs=norm_obs,
                planner=planner,
                info={},
                raw_actions={},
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
            raw_inf_ms = (time.perf_counter() - t_inf0) * 1000.0
            step_replan_ms = float(getattr(controller, "last_step_replan_ms", 0.0)) if controller is not None else 0.0
            inf_times_ms.append(max(0.0, raw_inf_ms - step_replan_ms))

            t_step0 = time.perf_counter()
            obs, state, _, done, last_info = env.step(actions)
            step_lat_ms = (time.perf_counter() - t_step0) * 1000.0
            step_latencies_ms.append(step_lat_ms)
            sf_times_ms.append(float(last_info.get("safety_filter_time_ms", 0.0)))
            ep_obs_cols += int(last_info.get("actual_obstacle_collisions", 0))
            ep_peer_cols += int(last_info.get("actual_peer_collisions", 0))
            ep_max_speed = max(ep_max_speed, float(last_info.get("max_executed_speed", 0.0)))
            ep_max_accel = max(ep_max_accel, float(last_info.get("max_executed_accel", 0.0)))
            if env.num_uavs > 1 and last_info.get("min_inter_uav_separation") is not None:
                step_sep = float(last_info["min_inter_uav_separation"])
                if math.isfinite(step_sep) and step_sep < min_peer_sep:
                    min_peer_sep = step_sep
            step_intervs = last_info.get("per_uav_interventions") or {}
            for j in range(num_uavs):
                if step_intervs.get(j, False):
                    per_uav_interv_counts[j] += 1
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
                    raw_actions=actions,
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
            per_uav_interv_counts=per_uav_interv_counts,
            steps_timeline=steps_timeline,
            inf_times_ms=inf_times_ms,
            ep_obs_cols=ep_obs_cols,
            ep_peer_cols=ep_peer_cols,
            min_peer_sep=min_peer_sep,
            rrt_planner=controller if planner == "rrt_star" else None,
            orca_planner=controller if planner == "astar_orca" else None,
            reset_plan_ms=reset_plan_ms,
            ckpt_path_used=ckpt_path_used,
            ckpt_meta_info=ckpt_meta_info,
            last_info=last_info,
            step_latencies_ms=step_latencies_ms,
            sf_times_ms=sf_times_ms,
            ep_max_speed=ep_max_speed,
            ep_max_accel=ep_max_accel,
            diff_stats=diff_stats,
            predicted_conflicts=predicted_conflicts,
            controller_class=(
                controller.__class__.__name__
                if controller is not None
                else ("HierarchicalAStar+PurePursuit" if planner == "hpa" else "AStar3D+PurePursuit")
            ),
        )

    def _build_step_snapshot(
        self,
        step_num: int,
        env: MultiUAVEnv,
        norm_obs: Tuple[Any, ...],
        planner: str,
        info: Dict[str, Any],
        raw_actions: Optional[Dict[int, np.ndarray]] = None,
        controller: Any = None,
    ) -> Dict[str, Any]:
        is_guided = isinstance(env, AStarGuidedEnv)
        is_rl = planner in RL_PLANNERS
        sens_r = float(env.cfg.perception.sensing_radius)
        v_max = max(1e-6, float(env.cfg.physics.v_max))
        uav_states: List[Dict[str, Any]] = []
        reg_size = float(env.cfg.planner.region_size)

        ref_disps = info.get("reference_disps", {})
        corr_disps = info.get("learned_corrections", {})
        wcorr_disps = info.get("weighted_corrections", {})
        exec_disps = info.get("executed_disps", {})
        devs = info.get("path_deviations", {})
        active_wps = info.get("active_waypoints", {})
        trk_stats = info.get("tracker_statuses", {})
        per_uav_interv = info.get("per_uav_interventions") or {}
        raw_actions = raw_actions or {}

        for j in range(env.num_uavs):
            pos = env.positions[j]
            vel = env.velocities[j]
            goal = env.stations[j]
            c_j, nvx, nvy, nvz, sensed_entries = nearest_and_sensed_obstacles_3d(
                pos,
                norm_obs,
                sensing_radius=sens_r,
                margin=0.0,
            )
            nearby_obs = len(sensed_entries)
            obs_vec_raw = np.array([nvx, nvy, nvz], dtype=np.float32)
            obs_vec_norm = float(np.linalg.norm(obs_vec_raw))
            near_rel = (obs_vec_raw / obs_vec_norm) if obs_vec_norm > 1e-6 else np.zeros(3, dtype=np.float32)

            visible_peers: List[int] = []
            min_peer = float("inf")
            for k in range(env.num_uavs):
                if k == j:
                    continue
                d_jk = float(np.linalg.norm(pos - env.positions[k]))
                if d_jk < min_peer:
                    min_peer = d_jk
                if d_jk <= sens_r:
                    visible_peers.append(k)

            active_wp_pos = None
            widx = 0
            if is_guided and env.path_valid.get(j, False) and env.global_paths.get(j):
                widx = min(int(active_wps.get(j, env.active_wp_indices.get(j, 0))), len(env.global_paths[j]) - 1)
                active_wp_pos = [round(float(x), 3) for x in env.global_paths[j][widx]]

            reg_id = [
                int(math.floor((float(pos[0]) - env.bounds[0]) / max(1.0, reg_size))),
                int(math.floor((float(pos[1]) - env.bounds[2]) / max(1.0, reg_size))),
                int(math.floor((float(pos[2]) - env.bounds[4]) / max(1.0, reg_size))),
            ]

            ref_vec_out = None
            if is_guided:
                rv = ref_disps.get(j, env.reference_disps.get(j, np.zeros(3)))
                ref_vec_out = [round(float(rv[0]), 3), round(float(rv[1]), 3), round(float(rv[2]), 3)]

            lcorr_out = None
            wcorr_out = None
            if is_rl:
                lcv = corr_disps.get(j, np.zeros(3))
                wcv = wcorr_disps.get(j, np.zeros(3))
                lcorr_out = [round(float(lcv[0]), 3), round(float(lcv[1]), 3), round(float(lcv[2]), 3)]
                wcorr_out = [round(float(wcv[0]), 3), round(float(wcv[1]), 3), round(float(wcv[2]), 3)]

            ex_v = exec_disps.get(j, vel * env.cfg.physics.delta_t)
            exec_vec_out = [round(float(ex_v[0]), 3), round(float(ex_v[1]), 3), round(float(ex_v[2]), 3)]

            goal_diff = goal - pos
            goal_dist = float(np.linalg.norm(goal_diff))
            t_rel = (goal_diff / goal_dist) if goal_dist > 1e-6 else np.zeros(3, dtype=np.float32)
            v_rel = vel / v_max
            obs_rel = near_rel if len(norm_obs) > 0 else np.zeros(3, dtype=np.float32)
            raw_act = raw_actions.get(j)
            neural_act_out = (
                [round(float(raw_act[0]), 3), round(float(raw_act[1]), 3), round(float(raw_act[2]), 3)]
                if (raw_act is not None and planner not in ("hpa", "astar"))
                else None
            )

            g_cost = round(float(env.total_path_length.get(j, 0.0)), 2)
            h_cost = round(goal_dist, 2)
            f_cost = round(g_cost + h_cost, 2)
            exp_nodes_cnt = (
                int(env.abstract_expansions.get(j, 0)) + int(env.fine_expansions.get(j, 0))
                if is_guided
                else (int(controller.node_expansions.get(j, 0)) if controller is not None and hasattr(controller, "node_expansions") else 0)
            )
            if is_guided:
                dir_note = f"{env.planner_type.upper()} waypoint #{widx} ({trk_stats.get(j, 'ACTIVE')})"
            elif planner == "rrt_star":
                dir_note = f"RRT* sampled tree steer (goal dist {h_cost:.1f} m)"
            elif planner == "astar_orca":
                dir_note = "A* ref + ORCA reciprocal velocity cone"
            elif planner == "sapf":
                dir_note = "Attractive-repulsive potential gradient"
            else:
                dir_note = f"Learned {PLANNER_LABELS.get(planner, planner)} policy step"

            uav_states.append({
                "id": j,
                "pos": [round(float(pos[0]), 3), round(float(pos[1]), 3), round(float(pos[2]), 3)],
                "vel": [round(float(vel[0]), 3), round(float(vel[1]), 3), round(float(vel[2]), 3)],
                "speed": round(float(np.linalg.norm(vel)), 2),
                "dist_to_goal": round(goal_dist, 2),
                "min_clearance": round(float(c_j), 2),
                "min_peer_sep": round(min_peer, 2) if math.isfinite(min_peer) else None,
                "sensing_radius": round(sens_r, 2),
                "arrived": bool(env.arrived_flags.get(j, False)),
                "collided": bool(env.collided_uavs.get(j, False)),
                "safety_intervened": bool(per_uav_interv.get(j, False)),
                "path_deviation": round(float(devs.get(j, 0.0)), 2),
                "active_waypoint": active_wp_pos,
                "reference_vector": ref_vec_out,
                "raw_action": [round(float(x), 4) for x in raw_act] if raw_act is not None else None,
                "learned_correction_vector": lcorr_out,
                "weighted_correction_vector": wcorr_out,
                "executed_vector": exec_vec_out,
                "nearby_obstacles_count": int(nearby_obs),
                "visible_peers": visible_peers,
                "region_id": reg_id,
                "tracker_status": trk_stats.get(j, "ACTIVE"),
                "explanation": {
                    "observation_target_rel": [round(float(x), 3) for x in t_rel],
                    "observation_vel_rel": [round(float(x), 3) for x in v_rel],
                    "observation_obstacle_rel": [round(float(x), 3) for x in obs_rel],
                    "apf_nominal": ref_vec_out,
                    "neural_action": neural_act_out,
                    "executed_control": exec_vec_out,
                    "g_cost": g_cost,
                    "h_cost": h_cost,
                    "f_cost": f_cost,
                    "explored_nodes_count": exp_nodes_cnt,
                    "direction_chosen": dir_note,
                },
            })

        return {"step": step_num, "uav_states": uav_states}

    @staticmethod
    def _extract_predicted_conflicts(
        env: MultiUAVEnv,
        nom_paths: Optional[Dict[int, List[np.ndarray]]] = None,
    ) -> List[Dict[str, Any]]:
        """Extracts 3D clusters where physics-accurate uncoordinated nominal flights violate `< 1.25 * d_safe`."""
        if env.num_uavs < 2:
            return []
        d_thresh = max(6.25, 1.25 * float(env.cfg.physics.d_safe))
        sim = env.simulate_nominal_kinematic_trajectories(paths=nom_paths, grid_res=10.0)
        if not sim.get("nominal_paths_valid", False):
            return []
        trajs = sim["trajs"]
        max_T = max(len(t) for t in trajs.values())
        padded: Dict[int, np.ndarray] = {
            j: np.concatenate([trajs[j], np.repeat(trajs[j][-1:], max_T - len(trajs[j]), axis=0)], axis=0)
            if len(trajs[j]) < max_T
            else trajs[j]
            for j in range(env.num_uavs)
        }

        clusters: List[Dict[str, Any]] = []
        for sk in range(max_T):
            for i in range(env.num_uavs):
                pi = padded[i][sk]
                for j in range(i + 1, env.num_uavs):
                    pj = padded[j][sk]
                    d = float(np.linalg.norm(pi - pj))
                    if d < d_thresh:
                        mid = 0.5 * (pi + pj)
                        if not any(float(np.linalg.norm(mid - np.asarray(c["pos"]))) < 12.0 for c in clusters):
                            clusters.append({
                                "pos": [round(float(mid[0]), 2), round(float(mid[1]), 2), round(float(mid[2]), 2)],
                                "radius": round(max(4.5, float(env.cfg.physics.d_safe)), 2),
                                "min_dist_m": round(d, 2),
                                "step": sk,
                                "pair": [i, j],
                            })
                        if len(clusters) >= 6:
                            return clusters
        return clusters

    def _finalize_payload(
        self,
        status: str,
        planner: str,
        mode_str: str,
        cfg: MasterConfig,
        env: MultiUAVEnv,
        trajectories: Dict[int, List[List[float]]],
        min_clear_per_uav: Dict[int, float],
        per_uav_interv_counts: Dict[int, int],
        steps_timeline: List[Dict[str, Any]],
        inf_times_ms: List[float],
        ep_obs_cols: int,
        ep_peer_cols: int,
        min_peer_sep: float,
        rrt_planner: Optional[RRTStarBaseline],
        reset_plan_ms: float,
        ckpt_path_used: Optional[str],
        last_info: Dict[str, Any],
        ckpt_meta_info: Optional[Dict[str, Any]] = None,
        orca_planner: Optional[AStarORCABaseline] = None,
        step_latencies_ms: Optional[List[float]] = None,
        sf_times_ms: Optional[List[float]] = None,
        ep_max_speed: float = 0.0,
        ep_max_accel: float = 0.0,
        diff_stats: Optional[Dict[str, Any]] = None,
        predicted_conflicts: Optional[List[Dict[str, Any]]] = None,
        controller_class: Optional[str] = None,
    ) -> Dict[str, Any]:
        is_guided = isinstance(env, AStarGuidedEnv)
        has_global_planner = is_guided or (orca_planner is not None) or (rrt_planner is not None)
        hpa_boxes_lookup = getattr(getattr(env, "planner", None), "region_boxes", {}) if is_guided else {}

        uavs_out: List[Dict[str, Any]] = []
        total_plan_ms = 0.0
        total_cached_query_ms = 0.0
        total_replan_ms = 0.0
        total_planned_len = 0.0

        for j in range(env.num_uavs):
            if is_guided:
                g_path = [[round(float(x), 3) for x in p] for p in env.global_paths.get(j, [])]
                abs_path = [[round(float(x), 3) for x in p] for p in env.abstract_paths.get(j, [])]
                portals = [[round(float(x), 3) for x in p] for p in env.portals_used.get(j, [])]
                reg_route = [list(r) for r in env.region_routes.get(j, [])]
                reg_boxes = [list(hpa_boxes_lookup[tuple(r)]) for r in reg_route if tuple(r) in hpa_boxes_lookup]
                raw_exp = env.explored_nodes_map.get(j, []) if hasattr(env, "explored_nodes_map") else []
                step_samp = max(1, len(raw_exp) // 400) if len(raw_exp) > 400 else 1
                exp_nodes = [[round(float(p[0]), 2), round(float(p[1]), 2), round(float(p[2]), 2)] for p in raw_exp[::step_samp][:400]]
                plan_len = float(env.planned_path_lengths.get(j, 0.0))
                p_ms = float(env.planning_times_ms.get(j, 0.0))
                cq_ms = float(getattr(env, "cached_query_times_ms", {}).get(j, p_ms))
                rp_ms = float(getattr(env, "replanning_times_ms", {}).get(j, 0.0))
                abs_exp = int(env.abstract_expansions.get(j, 0))
                fine_exp = int(env.fine_expansions.get(j, 0))
                fb = bool(env.planning_fallbacks.get(j, False))
                replan_c = int(env.replanning_counts.get(j, 0))
            elif orca_planner is not None:
                raw_p = getattr(orca_planner, "global_paths", {}).get(j) or []
                g_path = [[round(float(x), 3) for x in p] for p in raw_p]
                abs_path, portals, reg_route, reg_boxes, exp_nodes = [], [], [], [], []
                plan_len = float(getattr(orca_planner, "planned_path_lengths", {}).get(j, 0.0))
                if plan_len <= 0.0 and len(raw_p) >= 2:
                    plan_len = float(sum(np.linalg.norm(b - a) for a, b in zip(raw_p, raw_p[1:])))
                p_ms = float(getattr(orca_planner, "planning_times", {}).get(j, 0.0))
                cq_ms = float(getattr(orca_planner, "cached_query_times_ms", {}).get(j, p_ms))
                rp_ms = float(getattr(orca_planner, "replanning_times_ms", {}).get(j, 0.0))
                abs_exp = 0
                fine_exp = int(getattr(orca_planner, "node_expansions", {}).get(j, 0))
                fb = False
                replan_c = int(getattr(orca_planner, "replanning_counts", {}).get(j, 0))
            elif rrt_planner is not None:
                raw_p = rrt_planner.cached_paths.get(j) or []
                g_path = [[round(float(x), 3) for x in p] for p in raw_p]
                abs_path, portals, reg_route, reg_boxes = [], [], [], []
                exp_nodes = [[round(float(p[0]), 2), round(float(p[1]), 2), round(float(p[2]), 2)] for p in raw_p]
                plan_len = float(sum(np.linalg.norm(b - a) for a, b in zip(raw_p, raw_p[1:]))) if len(raw_p) >= 2 else 0.0
                p_ms = float(rrt_planner.planning_times.get(j, 0.0))
                cq_ms = float(getattr(rrt_planner, "cached_query_times_ms", {}).get(j, p_ms))
                rp_ms = float(getattr(rrt_planner, "replanning_times_ms", {}).get(j, 0.0))
                abs_exp = 0
                fine_exp = int(rrt_planner.node_expansions.get(j, 0))
                fb = False
                replan_c = int(rrt_planner.replanning_counts.get(j, 0))
            else:
                g_path, abs_path, portals, reg_route, reg_boxes, exp_nodes = [], [], [], [], [], []
                plan_len, p_ms, cq_ms, rp_ms, abs_exp, fine_exp, fb, replan_c = 0.0, 0.0, 0.0, 0.0, 0, 0, False, 0

            total_plan_ms += p_ms
            total_cached_query_ms += cq_ms
            total_replan_ms += rp_ms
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
                "explored_nodes": exp_nodes,
                "trajectory": trajectories[j],
                "planned_path_length": round(plan_len, 2) if has_global_planner else None,
                "executed_path_length": round(exec_len, 2),
                "planning_time_ms": round(cq_ms, 2) if has_global_planner else None,
                "abstract_expansions": abs_exp,
                "fine_expansions": fine_exp,
                "used_fallback": fb,
                "arrived": bool(env.arrived_flags.get(j, False)),
                "arrival_step": env.first_arrival_steps.get(j),
                "collided": bool(env.collided_uavs.get(j, False)),
                "safety_interventions": int(per_uav_interv_counts.get(j, 0)),
                "energy_j": round(float(env.cumulative_prop_energy.get(j, 0.0)), 2),
                "min_clearance": round(min_clear_per_uav.get(j, 50.0), 2),
                "replanning_count": replan_c,
            })

        total_exec_len = float(sum(env.total_path_length.values()))
        total_energy_j = float(sum(env.cumulative_prop_energy.values()))
        min_obs_clear = min(min_clear_per_uav.values(), default=50.0)
        eff_res_w = float(env.residual_weight) if is_guided else (1.0 if planner in RL_PLANNERS else None)
        if is_guided:
            cold_start_ms: Optional[float] = round(float(getattr(env, "cold_start_prep_ms", 0.0)), 2)
            cache_src = str(getattr(getattr(env, "planner", None), "cache_source", "n/a"))
        elif orca_planner is not None:
            cold_start_ms = round(float(getattr(orca_planner, "cold_start_prep_ms", 0.0)), 2)
            cache_src = str(getattr(getattr(orca_planner, "planner", None), "cache_source", "n/a"))
        else:
            cold_start_ms = None
            cache_src = "n/a"

        cached_query_ms: Optional[float] = round(total_cached_query_ms, 2) if has_global_planner else None
        total_planning_ms: Optional[float] = (
            round((cold_start_ms if (cold_start_ms is not None and cache_src == "miss") else 0.0) + total_plan_ms, 2)
            if has_global_planner
            else None
        )
        ckpt_status = "LOADED" if ckpt_path_used else ("NONE" if planner in RL_PLANNERS else "N/A")
        cmeta = ckpt_meta_info or {}
        ckpt_eps = cmeta.get("episodes")
        ckpt_smoke = bool(cmeta.get("is_smoke", False)) if ckpt_path_used else False
        ckpt_warn = None
        if ckpt_smoke and ckpt_path_used:
            ep_txt = f"{ckpt_eps}-episode " if ckpt_eps is not None else ""
            ckpt_warn = (
                f"Notice: loaded {ep_txt}smoke checkpoint ({os.path.basename(ckpt_path_used)}) — "
                f"weights are unconverged smoke test artifacts; results honestly reflect those weights."
            )

        ds = diff_stats or {}
        sim_duration_s = round(float(env.current_step * cfg.physics.delta_t), 2)
        flt_comp_t = last_info.get("fleet_completion_time_s")
        arrived_cnt = sum(1 for u in uavs_out if u["arrived"])

        return {
            "status": status,
            "error": None,
            "warning": ckpt_warn,
            "world": {
                "bounds": [
                    cfg.airspace.x_min, cfg.airspace.x_max,
                    cfg.airspace.y_min, cfg.airspace.y_max,
                    cfg.airspace.z_min, cfg.airspace.z_max,
                ],
                "obstacles": env.active_obstacles,
                "predicted_conflicts": list(predicted_conflicts or []),
                "region_size": cfg.planner.region_size,
                "voxel_resolution": cfg.planner.voxel_resolution,
                "sensing_radius": cfg.perception.sensing_radius,
                "d_safe": cfg.physics.d_safe,
                "obstacle_margin": cfg.physics.obstacle_margin,
                "reach_tolerance": cfg.physics.reach_tolerance,
                "delta_t": cfg.physics.delta_t,
            },
            "fleet": {
                "status": status,
                "planner": planner,
                "planner_label": PLANNER_LABELS.get(planner, planner),
                "mode": mode_str,
                "num_uavs": env.num_uavs,
                "arrived_count": arrived_cnt,
                "fleet_mission_success": bool(last_info.get("fleet_mission_success", False)),
                "arrival_rate_pct": round(float(last_info.get("final_arrival_rate", 0.0)), 1),
                "simulated_duration_s": sim_duration_s,
                "fleet_completion_time_s": round(float(flt_comp_t), 2) if flt_comp_t is not None else None,
                "actual_collisions": int(env.episode_actual_collisions),
                "physical_collisions": int(getattr(env, "episode_physical_collisions", env.episode_actual_collisions)),
                "actual_obstacle_collisions": int(ep_obs_cols),
                "actual_peer_collisions": int(ep_peer_cols),
                "safety_margin_violations": int(getattr(env, "episode_safety_margin_violations", 0)),
                "proposed_collisions": int(env.episode_proposed_collisions),
                "safety_interventions": int(env.episode_interventions),
                "velocity_limit_violations": int(getattr(env, "episode_velocity_violations", 0)),
                "acceleration_limit_violations": int(getattr(env, "episode_acceleration_violations", 0)),
                "emergency_braking_events": int(getattr(env, "episode_emergency_braking", 0)),
                "max_executed_speed_mps": round(float(ep_max_speed), 3),
                "max_executed_accel_mps2": round(float(ep_max_accel), 3),
                "kinematic_limits_verified": bool(
                    int(getattr(env, "episode_velocity_violations", 0)) == 0
                    and int(getattr(env, "episode_acceleration_violations", 0)) == 0
                ),
                "min_obstacle_clearance_m": round(min_obs_clear, 2),
                "min_inter_uav_separation_m": round(min_peer_sep, 2) if (env.num_uavs > 1 and math.isfinite(min_peer_sep)) else None,
                "sensing_radius": float(cfg.perception.sensing_radius),
                "obs_dim": int(env.obs_dim),
                "state_dim": int(env.state_dim),
                "controller_class": controller_class or PLANNER_LABELS.get(planner, planner),
                "total_planned_length_m": round(total_planned_len, 2) if has_global_planner else None,
                "total_executed_length_m": round(total_exec_len, 2),
                "total_energy_j": round(total_energy_j, 2),
                "cold_start_prep_ms": cold_start_ms,
                "cached_query_time_ms": cached_query_ms,
                "replanning_latency_ms": round(total_replan_ms, 2) if has_global_planner else None,
                "total_planning_time_ms": total_planning_ms,
                "cache_source": cache_src,
                "mean_inference_time_ms": round(float(np.mean(inf_times_ms)), 3) if inf_times_ms else 0.0,
                "mean_control_step_time_ms": round(float(np.mean(step_latencies_ms)), 3) if step_latencies_ms else 0.0,
                "mean_safety_filter_time_ms": round(float(np.mean(sf_times_ms)), 3) if sf_times_ms else 0.0,
                "steps_count": int(env.current_step),
                "interaction_difficulty": ds.get("interaction_difficulty"),
                "predicted_conflicting_pairs": ds.get("predicted_conflicting_pairs"),
                "predicted_min_inter_uav_dist_m": ds.get("predicted_min_inter_uav_dist_m"),
                "checkpoint_loaded": bool(ckpt_path_used is not None),
                "checkpoint_status": ckpt_status,
                "checkpoint_path": ckpt_path_used,
                "checkpoint_sha256": cmeta.get("checkpoint_sha256"),
                "checkpoint_episodes": ckpt_eps,
                "checkpoint_is_smoke": ckpt_smoke,
                "checkpoint_warning": ckpt_warn,
                "effective_residual_weight": eff_res_w,
            },
            "uavs": uavs_out,
            "steps_timeline": steps_timeline,
        }

    def compare_flights(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Runs matched synchronous multi-algorithm comparison keeping full visual trajectories."""
        planners = payload.get("planners") or list(PLANNER_LABELS.keys())
        ckpt_map = payload.get("checkpoint_paths") or {}
        if not isinstance(ckpt_map, dict):
            ckpt_map = {}

        comparisons: List[Dict[str, Any]] = []
        shared_world: Optional[Dict[str, Any]] = None
        for p_id in planners:
            sub_payload = dict(payload)
            sub_payload["planner"] = p_id
            if p_id in CLASSICAL_PLANNERS:
                sub_payload["checkpoint_path"] = None
            elif p_id in ckpt_map and ckpt_map[p_id]:
                sub_payload["checkpoint_path"] = ckpt_map[p_id]
            elif str(payload.get("planner", "")).lower() == p_id and payload.get("checkpoint_path"):
                sub_payload["checkpoint_path"] = payload.get("checkpoint_path")
            else:
                sub_payload["checkpoint_path"] = None
            res = self.simulate_mission(sub_payload)
            if shared_world is None and res.get("world"):
                shared_world = res["world"]
            comparisons.append({
                "planner": p_id,
                "label": PLANNER_LABELS.get(p_id, p_id),
                "status": res["status"],
                "error": res.get("error"),
                "warning": res.get("warning"),
                "fleet": res["fleet"],
                "uavs": res.get("uavs", []),
                "steps_timeline": res.get("steps_timeline", []),
            })
        return {"world": shared_world, "comparisons": comparisons}

    @staticmethod
    def _error_response(
        status: str,
        planner: str,
        mode_str: str,
        cfg: MasterConfig,
        message: str,
    ) -> Dict[str, Any]:
        ckpt_status = "MISSING" if status == "CHECKPOINT_NOT_LOADED" else ("INCOMPATIBLE" if status == "INCOMPATIBLE_CHECKPOINT" else "ERROR")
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
                "arrived_count": None,
                "fleet_mission_success": None,
                "arrival_rate_pct": None,
                "simulated_duration_s": None,
                "fleet_completion_time_s": None,
                "actual_collisions": None,
                "physical_collisions": None,
                "actual_obstacle_collisions": None,
                "actual_peer_collisions": None,
                "safety_margin_violations": None,
                "proposed_collisions": None,
                "safety_interventions": None,
                "velocity_limit_violations": None,
                "acceleration_limit_violations": None,
                "emergency_braking_events": None,
                "max_executed_speed_mps": None,
                "max_executed_accel_mps2": None,
                "kinematic_limits_verified": None,
                "min_obstacle_clearance_m": None,
                "min_inter_uav_separation_m": None,
                "total_planned_length_m": None,
                "total_executed_length_m": None,
                "total_energy_j": None,
                "cold_start_prep_ms": None,
                "cached_query_time_ms": None,
                "total_planning_time_ms": None,
                "cache_source": "n/a",
                "mean_inference_time_ms": None,
                "mean_control_step_time_ms": None,
                "mean_safety_filter_time_ms": None,
                "steps_count": 0,
                "checkpoint_loaded": False,
                "checkpoint_status": ckpt_status,
                "checkpoint_path": None,
                "checkpoint_sha256": None,
                "sensing_radius": float(cfg.perception.sensing_radius),
                "obs_dim": None,
                "state_dim": None,
                "controller_class": None,
                "effective_residual_weight": None,
                "error": message,
            },
            "uavs": [],
            "steps_timeline": [],
        }
