"""Navigation-Only 3D & 2D Trajectory Publication Renderers (CSV-Driven).

Renders actual logged UAV positions `(x, y, z)` from `benchmark_trajectories.csv`
against true 3D obstacle geometries (finite-height cylinders & 3D spheres) with
straight-segment piecewise trajectories (no artificial spline hallucination).
"""

import os
from typing import Any, List, Optional, Sequence
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import get_preset_config
from env.geometry import compute_min_obstacle_clearance_3d, normalize_obstacles


UAV_COLORS = ["#0284c7", "#8b5cf6", "#f59e0b", "#10b981"]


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
) -> Optional[str]:
    """Renders exact 3D multi-UAV paths from logged trajectory CSV."""
    if not traj_csv or not os.path.exists(traj_csv):
        return None
    df = pd.read_csv(traj_csv)
    if len(df) == 0:
        return None

    sub = df[df["method"] == method]
    if len(sub) == 0:
        method = str(df["method"].iloc[0])
        sub = df[df["method"] == method]

    use_preset = preset or str(sub["preset"].iloc[0])
    seed = episode_seed if episode_seed is not None else int(sub["episode_seed"].iloc[0])
    sub = sub[sub["episode_seed"] == seed]

    cfg = get_preset_config(use_preset)
    fig = plt.figure(figsize=(10, 8), dpi=220)
    ax = fig.add_subplot(111, projection="3d")
    _draw_3d_obstacles(ax, cfg.airspace.obstacles)

    for uav_id in sorted(sub["uav_id"].unique()):
        u_df = sub[sub["uav_id"] == uav_id].sort_values("step")
        c = UAV_COLORS[int(uav_id) % len(UAV_COLORS)]
        ax.plot(u_df["x"], u_df["y"], u_df["z"], color=c, linewidth=2.4, label=f"UAV #{uav_id}")
        ax.scatter([u_df["x"].iloc[0]], [u_df["y"].iloc[0]], [u_df["z"].iloc[0]], color=c, marker="o", s=45)
        ax.scatter([u_df["goal_x"].iloc[0]], [u_df["goal_y"].iloc[0]], [u_df["goal_z"].iloc[0]], color=c, marker="^", s=70)

    ax.set_xlim(cfg.airspace.x_min, cfg.airspace.x_max)
    ax.set_ylim(cfg.airspace.y_min, cfg.airspace.y_max)
    ax.set_zlim(cfg.airspace.z_min, cfg.airspace.z_max)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title(f"Synchronized 4-UAV 3D Trajectories: {method.upper()} ({use_preset}, seed={seed})")
    ax.legend(loc="best", fontsize=8.5)

    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_2d_topdown_and_clearance(
    traj_csv: str,
    save_path: str,
    method: str = "hpa",
    preset: Optional[str] = None,
    episode_seed: Optional[int] = None,
    reach_tolerance: float = 5.0,
) -> Optional[str]:
    """Renders top-down 2D tracks + per-step goal distance & 3D clearance from real CSV trace."""
    if not traj_csv or not os.path.exists(traj_csv):
        return None
    df = pd.read_csv(traj_csv)
    if len(df) == 0:
        return None

    sub = df[df["method"] == method]
    if len(sub) == 0:
        method = str(df["method"].iloc[0])
        sub = df[df["method"] == method]

    use_preset = preset or str(sub["preset"].iloc[0])
    seed = episode_seed if episode_seed is not None else int(sub["episode_seed"].iloc[0])
    sub = sub[sub["episode_seed"] == seed]
    cfg = get_preset_config(use_preset)
    norm_obs = normalize_obstacles(cfg.airspace.obstacles)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), dpi=220)
    ax_xy, ax_dist, ax_clr = axes[0], axes[1], axes[2]

    for obs in norm_obs:
        circ = plt.Circle((obs.cx, obs.cy), obs.radius, color="#e11d48", alpha=0.28)
        ax_xy.add_patch(circ)

    for uav_id in sorted(sub["uav_id"].unique()):
        u_df = sub[sub["uav_id"] == uav_id].sort_values("step")
        c = UAV_COLORS[int(uav_id) % len(UAV_COLORS)]
        ax_xy.plot(u_df["x"], u_df["y"], color=c, linewidth=2.2, label=f"UAV #{uav_id}")
        ax_xy.plot(u_df["x"].iloc[0], u_df["y"].iloc[0], "o", color=c, markersize=6)
        gx, gy, gz = float(u_df["goal_x"].iloc[0]), float(u_df["goal_y"].iloc[0]), float(u_df["goal_z"].iloc[0])
        ax_xy.plot(gx, gy, "^", color=c, markersize=8)
        ax_xy.add_patch(plt.Circle((gx, gy), reach_tolerance, color=c, alpha=0.14))

        pts = u_df[["x", "y", "z"]].to_numpy(dtype=np.float32)
        goal = np.array([gx, gy, gz], dtype=np.float32)
        dists = np.linalg.norm(pts - goal, axis=1)
        clrs = [compute_min_obstacle_clearance_3d(p, norm_obs, margin=0.0, default_if_empty=50.0) for p in pts]
        ax_dist.plot(u_df["step"], dists, color=c, linewidth=2.0, label=f"UAV #{uav_id}")
        ax_clr.plot(u_df["step"], clrs, color=c, linewidth=2.0, label=f"UAV #{uav_id}")

    ax_xy.set_xlim(cfg.airspace.x_min, cfg.airspace.x_max)
    ax_xy.set_ylim(cfg.airspace.y_min, cfg.airspace.y_max)
    ax_xy.set_xlabel("X (m)")
    ax_xy.set_ylabel("Y (m)")
    ax_xy.set_title(f"Top-Down Flight Paths ({method.upper()})")
    ax_xy.grid(True)
    ax_xy.legend(fontsize=8)

    ax_dist.axhline(reach_tolerance, color="#10b981", linestyle=":", linewidth=1.6, label="Arrival Radius")
    ax_dist.set_xlabel("Step")
    ax_dist.set_ylabel("Distance to Goal (m)")
    ax_dist.set_title("Goal Distance Over Time")
    ax_dist.grid(True)
    ax_dist.legend(fontsize=8)

    ax_clr.axhline(cfg.physics.obstacle_margin, color="#ef4444", linestyle="--", linewidth=1.4, label="Physical Margin")
    ax_clr.set_xlabel("Step")
    ax_clr.set_ylabel("3D Obstacle Surface Clearance (m)")
    ax_clr.set_title("True 3D Surface Clearance Over Time")
    ax_clr.grid(True)
    ax_clr.legend(fontsize=8)

    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path
