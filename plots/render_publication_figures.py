"""Navigation-Only 3D & 2D Trajectory Publication Renderers (CSV-Driven).

Renders actual logged UAV positions `(x, y, z)` from `benchmark_trajectories.csv`
against true 3D obstacle geometries (finite-height cylinders & 3D spheres) with
straight-segment piecewise trajectories (no artificial spline hallucination).
"""

import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import UAVPhysicsConfig, get_preset_config
from env.geometry import compute_min_obstacle_clearance_3d, normalize_obstacles


plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "font.sans-serif": ["DejaVu Sans", "Arial", "sans-serif"],
})

UAV_COLORS = [
    "#0284c7", "#8b5cf6", "#f59e0b", "#10b981",
    "#ef4444", "#06b6d4", "#ec4899", "#84cc16",
    "#f97316", "#6366f1", "#14b8a6", "#a855f7",
]

METHOD_DISPLAY_NAMES = {
    "astar": "Flat 3D A*",
    "hpa": "Portal 3D HPA*",
    "astar_orca": "3D A* + ORCA",
    "rrt_star": "3D RRT*",
    "sapf": "3D SAPF",
    "mappo_pure": "Pure MAPPO",
    "ippo": "IPPO",
    "maddpg": "MADDPG",
    "cppo": "CPPO",
    "astar_mappo": "A* + MAPPO",
    "hpa_mappo": "HPA* + MAPPO",
}


def _save_fig_outputs(fig: Any, save_path: str, save_pdf: bool = False) -> None:
    out_dir = os.path.dirname(save_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    if save_pdf:
        base, _ = os.path.splitext(save_path)
        fig.savefig(base + ".pdf", bbox_inches="tight")


def _load_recorded_episode_env(
    traj_csv: str,
    sub: pd.DataFrame,
    method: str,
    seed: int,
    preset_override: Optional[str],
    reach_tolerance_override: Optional[float],
    meta_json: Optional[str] = None,
) -> Tuple[str, List[Any], Tuple[float, float, float, float, float, float], float, float]:
    """Loads recorded obstacles, bounds, tolerance, and margin from benchmark metadata/CSV."""
    use_preset = preset_override or str(sub["preset"].iloc[0])
    meta_path = meta_json or os.path.join(os.path.dirname(traj_csv), "benchmark_trajectories_meta.json")
    manifest_path = os.path.join(os.path.dirname(traj_csv), "benchmark_manifest.json")

    ep_meta: Optional[Dict[str, Any]] = None
    if meta_path and os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as mf:
                raw_meta = json.load(mf)
            episodes_dict = raw_meta.get("episodes", raw_meta) if isinstance(raw_meta, dict) else {}
            ep_meta = episodes_dict.get(f"{method}::{seed}")
        except Exception:
            ep_meta = None

    if ep_meta is not None:
        obstacles = list(ep_meta.get("obstacles", []))
        b = ep_meta.get("bounds", [0.0, 200.0, 0.0, 200.0, 0.0, 100.0])
        bounds = (float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(b[4]), float(b[5]))
        default_tol = UAVPhysicsConfig().reach_tolerance
        reach_tol = float(
            reach_tolerance_override
            if reach_tolerance_override is not None
            else ep_meta.get("reach_tolerance", default_tol)
        )
        obs_margin = float(ep_meta.get("obstacle_margin", UAVPhysicsConfig().obstacle_margin))
        use_preset = preset_override or str(ep_meta.get("preset", use_preset))
        return use_preset, obstacles, bounds, reach_tol, obs_margin

    cfg = get_preset_config(use_preset)
    bounds = (
        float(cfg.airspace.x_min), float(cfg.airspace.x_max),
        float(cfg.airspace.y_min), float(cfg.airspace.y_max),
        float(cfg.airspace.z_min), float(cfg.airspace.z_max),
    )
    obstacles = list(cfg.airspace.obstacles)
    csv_tol = float(sub["reach_tolerance"].iloc[0]) if "reach_tolerance" in sub.columns else float(cfg.physics.reach_tolerance)
    csv_margin = float(sub["obstacle_margin"].iloc[0]) if "obstacle_margin" in sub.columns else float(cfg.physics.obstacle_margin)
    if manifest_path and os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as mnf:
                man = json.load(mnf)
            mcfg = man.get("config") or {}
            air = mcfg.get("airspace") or {}
            phy = mcfg.get("physics") or {}
            if air.get("obstacles") is not None:
                obstacles = list(air["obstacles"])
            if all(k in air for k in ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")):
                bounds = (float(air["x_min"]), float(air["x_max"]), float(air["y_min"]), float(air["y_max"]), float(air["z_min"]), float(air["z_max"]))
            if "reach_tolerance" not in sub.columns and "reach_tolerance" in phy:
                csv_tol = float(phy["reach_tolerance"])
            if "obstacle_margin" not in sub.columns and "obstacle_margin" in phy:
                csv_margin = float(phy["obstacle_margin"])
        except Exception:
            pass

    reach_tol = float(reach_tolerance_override if reach_tolerance_override is not None else csv_tol)
    return use_preset, obstacles, bounds, reach_tol, csv_margin


def _load_reference_paths(
    traj_csv: str,
    method: str,
    seed: int,
    meta_json: Optional[str] = None,
) -> Dict[int, np.ndarray]:
    """Loads planned initial global reference paths recorded alongside trajectories."""
    meta_path = meta_json or os.path.join(os.path.dirname(traj_csv), "benchmark_trajectories_meta.json")
    if not meta_path or not os.path.exists(meta_path):
        return {}
    try:
        with open(meta_path, "r", encoding="utf-8") as mf:
            raw_meta = json.load(mf)
        episodes_dict = raw_meta.get("episodes", raw_meta) if isinstance(raw_meta, dict) else {}
        ep_meta = episodes_dict.get(f"{method}::{seed}") or {}
        ref_raw = ep_meta.get("reference_paths") or {}
        return {
            int(k): np.asarray(v, dtype=np.float32)
            for k, v in ref_raw.items()
            if isinstance(v, (list, tuple)) and len(v) >= 2
        }
    except Exception:
        return {}


def _pick_representative_seed(
    df_sub: pd.DataFrame,
    episode_seed: Optional[int],
    methods: Optional[Sequence[str]] = None,
) -> int:
    if episode_seed is not None:
        return int(episode_seed)
    use_df = df_sub
    if methods and "method" in df_sub.columns and "episode_seed" in df_sub.columns:
        seed_sets = [
            set(df_sub[df_sub["method"] == m]["episode_seed"].dropna().astype(int).tolist())
            for m in methods
        ]
        seed_sets = [s for s in seed_sets if s]
        if seed_sets:
            common = set.intersection(*seed_sets)
            if common:
                use_df = df_sub[df_sub["episode_seed"].astype(int).isin(common)]
    if "scenario_mode" in use_df.columns:
        for pref in ("crossing", "opposing", "bottleneck", "swap", "merging", "obstacle_constrained"):
            hit = use_df[use_df["scenario_mode"].astype(str) == pref]
            if len(hit) > 0:
                return int(hit["episode_seed"].iloc[0])
    if "episode_seed" in use_df.columns and len(use_df) > 0:
        return int(use_df["episode_seed"].iloc[0])
    if "episode_seed" in df_sub.columns and len(df_sub) > 0:
        return int(df_sub["episode_seed"].iloc[0])
    return 0


def _draw_3d_obstacles(ax: Any, obstacles: Sequence[Any]) -> None:
    norm_obs = normalize_obstacles(obstacles)
    theta = np.linspace(0, 2 * np.pi, 24)
    for obs in norm_obs:
        if obs.kind == "sphere":
            u = np.linspace(0, 2 * np.pi, 18)
            v = np.linspace(0, np.pi, 12)
            xs = obs.cx + obs.radius * np.outer(np.cos(u), np.sin(v))
            ys = obs.cy + obs.radius * np.outer(np.sin(u), np.sin(v))
            zs = obs.cz + obs.radius * np.outer(np.ones_like(u), np.cos(v))
            ax.plot_surface(xs, ys, zs, color="#e11d48", alpha=0.28, linewidth=0.2)
        else:
            z_vals = np.linspace(obs.z_min, obs.z_max, 2)
            tc, zc = np.meshgrid(theta, z_vals)
            xs = obs.cx + obs.radius * np.cos(tc)
            ys = obs.cy + obs.radius * np.sin(tc)
            ax.plot_surface(xs, ys, zc, color="#e11d48", alpha=0.26, linewidth=0.2)


def plot_3d_multi_uav_trajectories(
    traj_csv: str,
    save_path: str,
    method: str = "hpa",
    preset: Optional[str] = None,
    episode_seed: Optional[int] = None,
    meta_json: Optional[str] = None,
    strict: bool = False,
    save_pdf: bool = False,
) -> Optional[str]:
    """Renders exact 3D multi-UAV paths from logged trajectory CSV & recorded obstacles."""
    if not traj_csv or not os.path.exists(traj_csv):
        return None
    df = pd.read_csv(traj_csv)
    if len(df) == 0:
        return None

    sub = df[df["method"] == method]
    if len(sub) == 0:
        msg = f"No trajectory rows found for requested method={method!r} in '{traj_csv}'."
        if strict:
            raise ValueError(msg)
        print(f"[Plotter] Skipping {save_path}: {msg}")
        return None

    seed = _pick_representative_seed(sub, episode_seed)
    if "episode_seed" in sub.columns:
        sub = sub[sub["episode_seed"] == seed]
    if len(sub) == 0:
        msg = f"No trajectory rows found for method={method!r}, episode_seed={seed} in '{traj_csv}'."
        if strict:
            raise ValueError(msg)
        print(f"[Plotter] Skipping {save_path}: {msg}")
        return None

    use_preset, obstacles, bounds, _, _ = _load_recorded_episode_env(
        traj_csv, sub, method, seed, preset, None, meta_json=meta_json
    )
    ref_paths = _load_reference_paths(traj_csv, method, seed, meta_json=meta_json)
    fig = plt.figure(figsize=(9.6, 7.6), dpi=300, facecolor="white")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("white")
    _draw_3d_obstacles(ax, obstacles)

    uav_ids = sorted(sub["uav_id"].unique())
    for idx_u, uav_id in enumerate(uav_ids):
        u_df = sub[sub["uav_id"] == uav_id].sort_values("step")
        c = UAV_COLORS[int(uav_id) % len(UAV_COLORS)]
        rp = ref_paths.get(int(uav_id))
        if rp is not None and len(rp) >= 2:
            rp_lbl = "Ref Path" if idx_u == 0 else None
            ax.plot(rp[:, 0], rp[:, 1], rp[:, 2], color=c, linestyle="--", linewidth=1.25, alpha=0.55, label=rp_lbl)
        ax.plot(u_df["x"], u_df["y"], u_df["z"], color=c, linewidth=2.2, label=f"UAV #{uav_id}")
        ax.scatter([u_df["x"].iloc[0]], [u_df["y"].iloc[0]], [u_df["z"].iloc[0]], color=c, marker="o", s=45, edgecolors="white", linewidths=0.5)
        ax.scatter([u_df["goal_x"].iloc[0]], [u_df["goal_y"].iloc[0]], [u_df["goal_z"].iloc[0]], color=c, marker="^", s=70, edgecolors="black", linewidths=0.4)

    ax.view_init(elev=28, azim=-55)
    ax.set_xlim(bounds[0], bounds[1])
    ax.set_ylim(bounds[2], bounds[3])
    ax.set_zlim(bounds[4], bounds[5])
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    disp_m = METHOD_DISPLAY_NAMES.get(method, method.upper())
    sc_tag = str(sub["scenario_mode"].iloc[0]) if "scenario_mode" in sub.columns else ""
    sc_suffix = f", {sc_tag}" if sc_tag else ""
    ax.set_title(f"{len(uav_ids)}-UAV 3D Trajectories: {disp_m} ({use_preset}{sc_suffix}, seed={seed})", fontsize=11)
    if len(uav_ids) <= 8:
        ax.legend(loc="upper right", fontsize=7.8, frameon=True, framealpha=0.9)

    fig.tight_layout()
    _save_fig_outputs(fig, save_path, save_pdf=save_pdf)
    plt.close(fig)
    return save_path


def plot_2d_topdown_and_clearance(
    traj_csv: str,
    save_path: str,
    method: str = "hpa",
    preset: Optional[str] = None,
    episode_seed: Optional[int] = None,
    reach_tolerance: Optional[float] = None,
    meta_json: Optional[str] = None,
    strict: bool = False,
    save_pdf: bool = False,
) -> Optional[str]:
    """Renders top-down 2D tracks + per-step goal distance & 3D clearance from real CSV & recorded env."""
    if not traj_csv or not os.path.exists(traj_csv):
        return None
    df = pd.read_csv(traj_csv)
    if len(df) == 0:
        return None

    sub = df[df["method"] == method]
    if len(sub) == 0:
        msg = f"No trajectory rows found for requested method={method!r} in '{traj_csv}'."
        if strict:
            raise ValueError(msg)
        print(f"[Plotter] Skipping {save_path}: {msg}")
        return None

    seed = _pick_representative_seed(sub, episode_seed)
    if "episode_seed" in sub.columns:
        sub = sub[sub["episode_seed"] == seed]
    if len(sub) == 0:
        msg = f"No trajectory rows found for method={method!r}, episode_seed={seed} in '{traj_csv}'."
        if strict:
            raise ValueError(msg)
        print(f"[Plotter] Skipping {save_path}: {msg}")
        return None

    use_preset, obstacles, bounds, use_tol, use_margin = _load_recorded_episode_env(
        traj_csv, sub, method, seed, preset, reach_tolerance, meta_json=meta_json
    )
    ref_paths = _load_reference_paths(traj_csv, method, seed, meta_json=meta_json)
    norm_obs = normalize_obstacles(obstacles)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), dpi=220)
    ax_xy, ax_dist, ax_clr = axes[0], axes[1], axes[2]

    for obs in norm_obs:
        circ = plt.Circle((obs.cx, obs.cy), obs.radius, color="#e11d48", alpha=0.28)
        ax_xy.add_patch(circ)

    for idx_u, uav_id in enumerate(sorted(sub["uav_id"].unique())):
        u_df = sub[sub["uav_id"] == uav_id].sort_values("step")
        c = UAV_COLORS[int(uav_id) % len(UAV_COLORS)]
        rp = ref_paths.get(int(uav_id))
        if rp is not None and len(rp) >= 2:
            rp_lbl = "Ref Path" if idx_u == 0 else None
            ax_xy.plot(rp[:, 0], rp[:, 1], color=c, linestyle="--", linewidth=1.25, alpha=0.55, label=rp_lbl)
        ax_xy.plot(u_df["x"], u_df["y"], color=c, linewidth=2.2, label=f"UAV #{uav_id}")
        ax_xy.plot(u_df["x"].iloc[0], u_df["y"].iloc[0], "o", color=c, markersize=6)
        gx, gy, gz = float(u_df["goal_x"].iloc[0]), float(u_df["goal_y"].iloc[0]), float(u_df["goal_z"].iloc[0])
        ax_xy.plot(gx, gy, "^", color=c, markersize=8)
        ax_xy.add_patch(plt.Circle((gx, gy), use_tol, color=c, alpha=0.14))

        pts = u_df[["x", "y", "z"]].to_numpy(dtype=np.float32)
        goal = np.array([gx, gy, gz], dtype=np.float32)
        dists = np.linalg.norm(pts - goal, axis=1)
        clrs = [compute_min_obstacle_clearance_3d(p, norm_obs, margin=0.0, default_if_empty=50.0) for p in pts]
        ax_dist.plot(u_df["step"], dists, color=c, linewidth=2.0, label=f"UAV #{uav_id}")
        ax_clr.plot(u_df["step"], clrs, color=c, linewidth=2.0, label=f"UAV #{uav_id}")

    ax_xy.set_xlim(bounds[0], bounds[1])
    ax_xy.set_ylim(bounds[2], bounds[3])
    ax_xy.set_xlabel("X (m)")
    ax_xy.set_ylabel("Y (m)")
    ax_xy.set_title(f"Top-Down Flight Paths ({method.upper()}, {use_preset})")
    ax_xy.grid(True)
    ax_xy.legend(fontsize=8)

    ax_dist.axhline(use_tol, color="#10b981", linestyle=":", linewidth=1.6, label=f"Arrival Radius ({use_tol:.1f} m)")
    ax_dist.set_xlabel("Step")
    ax_dist.set_ylabel("Distance to Goal (m)")
    ax_dist.set_title("Goal Distance Over Time")
    ax_dist.grid(True)
    ax_dist.legend(fontsize=8)

    ax_clr.axhline(use_margin, color="#ef4444", linestyle="--", linewidth=1.4, label=f"Physical Margin ({use_margin:.1f} m)")
    ax_clr.set_xlabel("Step")
    ax_clr.set_ylabel("3D Obstacle Surface Clearance (m)")
    ax_clr.set_title("True 3D Surface Clearance Over Time")
    ax_clr.grid(True)
    ax_clr.legend(fontsize=8)

    fig.tight_layout()
    _save_fig_outputs(fig, save_path, save_pdf=save_pdf)
    plt.close(fig)
    return save_path


def plot_multi_algorithm_3d_comparison(
    traj_csv: str,
    save_path: str,
    methods: Optional[Sequence[str]] = None,
    episode_seed: Optional[int] = None,
    meta_json: Optional[str] = None,
    save_pdf: bool = False,
) -> Optional[str]:
    """Side-by-side 3D comparison grid of logged algorithms on the exact recorded environment."""
    if not traj_csv or not os.path.exists(traj_csv):
        return None
    df = pd.read_csv(traj_csv)
    if len(df) == 0:
        return None

    avail = list(dict.fromkeys(df["method"]))
    target_methods = [m for m in methods if m in avail] if methods else avail
    if not target_methods:
        return None

    seed = _pick_representative_seed(df[df["method"].isin(target_methods)], episode_seed, methods=target_methods)
    n_panels = len(target_methods)
    cols = min(3, n_panels)
    rows = (n_panels + cols - 1) // cols
    fig = plt.figure(figsize=(6.2 * cols, 5.4 * rows), dpi=220)

    for idx, m in enumerate(target_methods, 1):
        sub = df[(df["method"] == m) & (df["episode_seed"] == seed)]
        if len(sub) == 0:
            sub = df[df["method"] == m]
            m_seed = _pick_representative_seed(sub, None)
            sub = sub[sub["episode_seed"] == m_seed]
        else:
            m_seed = seed
        use_preset, obstacles, bounds, _, _ = _load_recorded_episode_env(
            traj_csv, sub, m, m_seed, None, None, meta_json=meta_json
        )
        ref_paths = _load_reference_paths(traj_csv, m, m_seed, meta_json=meta_json)
        ax = fig.add_subplot(rows, cols, idx, projection="3d")
        ax.set_facecolor("white")
        _draw_3d_obstacles(ax, obstacles)
        uav_ids = sorted(sub["uav_id"].unique())
        for idx_u, uav_id in enumerate(uav_ids):
            u_df = sub[sub["uav_id"] == uav_id].sort_values("step")
            c = UAV_COLORS[int(uav_id) % len(UAV_COLORS)]
            rp = ref_paths.get(int(uav_id))
            if rp is not None and len(rp) >= 2:
                ax.plot(rp[:, 0], rp[:, 1], rp[:, 2], color=c, linestyle="--", linewidth=1.1, alpha=0.50)
            ax.plot(u_df["x"], u_df["y"], u_df["z"], color=c, linewidth=2.0, label=f"UAV #{uav_id}")
            ax.scatter([u_df["x"].iloc[0]], [u_df["y"].iloc[0]], [u_df["z"].iloc[0]], color=c, marker="o", s=28)
            ax.scatter([u_df["goal_x"].iloc[0]], [u_df["goal_y"].iloc[0]], [u_df["goal_z"].iloc[0]], color=c, marker="^", s=45)
        ax.view_init(elev=28, azim=-55)
        ax.set_xlim(bounds[0], bounds[1])
        ax.set_ylim(bounds[2], bounds[3])
        ax.set_zlim(bounds[4], bounds[5])
        ax.set_xlabel("X (m)", fontsize=8)
        ax.set_ylabel("Y (m)", fontsize=8)
        ax.set_zlabel("Z (m)", fontsize=8)
        disp_m = METHOD_DISPLAY_NAMES.get(m, m.upper())
        ax.set_title(f"{disp_m} ({use_preset}, seed={m_seed})", fontsize=10)
        if idx == 1 and len(uav_ids) <= 8:
            ax.legend(loc="best", fontsize=7.5)

    fig.tight_layout()
    _save_fig_outputs(fig, save_path, save_pdf=save_pdf)
    plt.close(fig)
    return save_path


def plot_cooperative_interaction_timelines(
    traj_csv: str,
    save_path: str,
    methods: Optional[Sequence[str]] = None,
    episode_seed: Optional[int] = None,
    meta_json: Optional[str] = None,
    save_pdf: bool = False,
) -> Optional[str]:
    """Plots min inter-UAV separation, mean fleet speed, and cumulative interventions vs time."""
    if not traj_csv or not os.path.exists(traj_csv):
        return None
    df = pd.read_csv(traj_csv)
    if len(df) == 0:
        return None

    avail = list(dict.fromkeys(df["method"]))
    pref_order = ["hpa", "hpa_mappo", "astar_mappo", "astar_orca", "mappo_pure", "ippo", "sapf"]
    target_methods = [m for m in (methods or pref_order) if m in avail]
    if not target_methods:
        target_methods = avail[:5]

    seed = _pick_representative_seed(df[df["method"].isin(target_methods)], episode_seed, methods=target_methods)
    p_cfg = UAVPhysicsConfig()
    d_safe = float(p_cfg.d_safe)
    delta_t = float(p_cfg.delta_t)
    v_max = float(p_cfg.v_max)

    meta_path = meta_json or os.path.join(os.path.dirname(traj_csv), "benchmark_trajectories_meta.json")
    episodes_dict: Dict[str, Any] = {}
    if meta_path and os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as mf:
                raw_m = json.load(mf)
            episodes_dict = raw_m.get("episodes", raw_m) if isinstance(raw_m, dict) else {}
        except Exception:
            episodes_dict = {}

    series_data = []
    sc_label = ""
    for m in target_methods:
        sub = df[(df["method"] == m) & (df["episode_seed"] == seed)]
        if len(sub) == 0:
            sub = df[df["method"] == m]
            m_seed = _pick_representative_seed(sub, None)
            sub = sub[sub["episode_seed"] == m_seed]
        else:
            m_seed = seed
        if len(sub) == 0:
            continue
        if not sc_label and "scenario_mode" in sub.columns:
            sc_label = str(sub["scenario_mode"].iloc[0])

        ep_meta = episodes_dict.get(f"{m}::{m_seed}") or {}
        dt_m = float(ep_meta.get("delta_t", delta_t))
        d_safe = float(ep_meta.get("d_safe", d_safe))

        steps = sorted(sub["step"].unique())
        times_s: List[float] = []
        min_pair_ds: List[float] = []
        mean_speeds: List[float] = []
        cum_ivs: List[float] = []
        cum_iv = 0.0
        for st in steps:
            s_df = sub[sub["step"] == st].sort_values("uav_id")
            times_s.append(float(st) * dt_m)
            if "min_peer_dist_m" in s_df.columns:
                md = float(s_df["min_peer_dist_m"].min())
            else:
                pts = s_df[["x", "y", "z"]].to_numpy(dtype=np.float32)
                arr_f = s_df["arrived"].to_numpy(dtype=int) if "arrived" in s_df.columns else np.zeros(len(pts), dtype=int)
                md = 100.0
                for a_i in range(len(pts)):
                    for b_i in range(a_i + 1, len(pts)):
                        if arr_f[a_i] and arr_f[b_i]:
                            continue
                        d_ab = float(np.linalg.norm(pts[a_i] - pts[b_i]))
                        if d_ab < md:
                            md = d_ab
            min_pair_ds.append(md)
            if "speed" in s_df.columns:
                active_spd = s_df[s_df["arrived"] == 0]["speed"] if ("arrived" in s_df.columns and (s_df["arrived"] == 0).any()) else s_df["speed"]
                mean_speeds.append(float(active_spd.mean()))
            else:
                mean_speeds.append(0.0)
            if "step_interventions" in s_df.columns:
                cum_iv += float(s_df["step_interventions"].max())
            cum_ivs.append(cum_iv)
        series_data.append((m, times_s, min_pair_ds, mean_speeds, cum_ivs))

    if not series_data:
        return None

    palette = {
        "hpa": "#ef4444",
        "hpa_mappo": "#0284c7",
        "astar_mappo": "#6366f1",
        "astar_orca": "#10b981",
        "mappo_pure": "#f59e0b",
        "ippo": "#ec4899",
        "sapf": "#64748b",
    }
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.8), dpi=240, facecolor="white")
    ax_sep, ax_spd, ax_iv = axes[0], axes[1], axes[2]

    for m, ts, seps, spds, ivs in series_data:
        col = palette.get(m, "#334155")
        lbl = METHOD_DISPLAY_NAMES.get(m, m.upper())
        ls = "--" if m == "hpa" else "-"
        lw = 2.4 if m in ("hpa_mappo", "hpa", "astar_orca") else 1.8
        ax_sep.plot(ts, seps, color=col, linestyle=ls, linewidth=lw, label=lbl)
        ax_spd.plot(ts, spds, color=col, linestyle=ls, linewidth=lw, label=lbl)
        ax_iv.plot(ts, ivs, color=col, linestyle=ls, linewidth=lw, label=lbl)

    ax_sep.axhspan(0.0, d_safe, color="#fee2e2", alpha=0.55)
    ax_sep.axhline(d_safe, color="#dc2626", linestyle="--", linewidth=1.4, label=f"d_safe = {d_safe:.1f} m")
    ax_sep.axhline(8.5, color="#f59e0b", linestyle=":", linewidth=1.2, label="CPA Margin (8.5 m)")
    ax_sep.set_xlabel("Simulated Time (s)")
    ax_sep.set_ylabel("Min Inter-UAV Separation (m)")
    ax_sep.set_title("Min Peer Separation Over Time")
    ax_sep.set_ylim(bottom=0.0)
    ax_sep.grid(True, alpha=0.35)
    ax_sep.legend(loc="best", fontsize=7.6, frameon=True)

    ax_spd.axhline(v_max, color="#64748b", linestyle=":", linewidth=1.2, label=f"v_max = {v_max:.1f} m/s")
    ax_spd.set_xlabel("Simulated Time (s)")
    ax_spd.set_ylabel("Active Mean Fleet Speed (m/s)")
    ax_spd.set_title("Fleet Speed Profile (Stall vs Cruise)")
    ax_spd.set_ylim(0.0, v_max * 1.15)
    ax_spd.grid(True, alpha=0.35)
    ax_spd.legend(loc="best", fontsize=7.6, frameon=True)

    ax_iv.set_xlabel("Simulated Time (s)")
    ax_iv.set_ylabel("Cumulative SafetyFilter Interventions")
    ax_iv.set_title("Cumulative Safety Interventions Over Time")
    ax_iv.set_ylim(bottom=0.0)
    ax_iv.grid(True, alpha=0.35)
    ax_iv.legend(loc="best", fontsize=7.6, frameon=True)

    title_mode = sc_label or "cooperative"
    fig.suptitle(f"Cooperative Conflict Dynamics ({title_mode}, seed={seed})", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save_fig_outputs(fig, save_path, save_pdf=save_pdf)
    plt.close(fig)
    return save_path
