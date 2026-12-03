"""Navigation-Only Quantitative Curves & Benchmark Plots (CSV-Driven).

All figures are computed directly from actual training CSV logs, multi-seed
benchmark CSV summaries (mean +- 95% CI), or exact `AerodynamicsModel` physics.
Zero hardcoded metrics, zero MEC/offloading curves.
"""

import os
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from env.aerodynamics import AerodynamicsModel


plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "font.sans-serif": ["DejaVu Sans", "Arial", "sans-serif"],
    "axes.edgecolor": "#334155",
    "axes.linewidth": 1.0,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.alpha": 0.65,
})

PALETTE = ["#0284c7", "#10b981", "#f59e0b", "#8b5cf6", "#ef4444", "#06b6d4", "#ec4899", "#64748b", "#84cc16", "#f97316", "#4f46e5"]

METHOD_STYLE = {
    "astar": ("Flat 3D A*", "#2563eb", "o"),
    "hpa": ("Portal 3D HPA*", "#0ea5e9", "s"),
    "astar_orca": ("3D A* + ORCA", "#10b981", "^"),
    "rrt_star": ("3D RRT*", "#f59e0b", "D"),
    "sapf": ("3D SAPF", "#f97316", "v"),
    "mappo_pure": ("Pure MAPPO", "#8b5cf6", "P"),
    "ippo": ("IPPO", "#ec4899", "X"),
    "maddpg": ("MADDPG", "#ef4444", "*"),
    "cppo": ("CPPO", "#64748b", "p"),
    "astar_mappo": ("A* + MAPPO", "#14b8a6", "h"),
    "hpa_mappo": ("HPA* + MAPPO", "#059669", "o"),
}


def _style_for_method(method: str, raw_label: Optional[str] = None, fallback_idx: int = 0) -> tuple:
    m = str(method).strip().lower()
    if m in METHOD_STYLE:
        canon, col, mk = METHOD_STYLE[m]
        if raw_label and ("(" in str(raw_label)):
            # Preserve explicit ablation suffixes like (Zero Residual), (Trained), (Untrained)
            return str(raw_label).replace("Portal 3D HPA* + MAPPO", "HPA* + MAPPO"), col, mk
        return canon, col, mk
    lbl = str(raw_label) if raw_label else str(method)
    return lbl, PALETTE[fallback_idx % len(PALETTE)], "o"


def _row_labels_and_colors(df: pd.DataFrame) -> tuple:
    labels, colors = [], []
    for idx, row in df.iterrows():
        lbl, col, _ = _style_for_method(row.get("method", f"m{idx}"), row.get("label"), int(idx))
        labels.append(lbl)
        colors.append(col)
    return labels, colors


def _rolling_mean(series: pd.Series, window: int = 20) -> pd.Series:
    w = max(1, min(window, max(1, len(series))))
    return series.rolling(window=w, min_periods=1).mean()


def _save_fig_outputs(fig: Any, save_path: str, save_pdf: bool = False) -> None:
    out_dir = os.path.dirname(save_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    if save_pdf:
        base, _ = os.path.splitext(save_path)
        fig.savefig(base + ".pdf", bbox_inches="tight")


def plot_aerodynamic_power_curve(
    aero: Optional[AerodynamicsModel],
    save_path: str,
    save_pdf: bool = False,
) -> str:
    """Plots Zeng et al. (2019) rotary-wing propulsion power & transport efficiency vs airspeed."""
    aero = aero or AerodynamicsModel(v_max=5.0)
    vs = np.linspace(0.0, aero.v_max, 200)
    powers = np.array([aero.power(float(v)) for v in vs])
    cost_per_m = np.where(vs > 0.5, powers / np.maximum(0.5, vs), np.nan)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=220)
    axes[0].plot(vs, powers, color="#0284c7", linewidth=2.4)
    axes[0].set_xlabel("Horizontal / 3D Airspeed V (m/s)")
    axes[0].set_ylabel("Propulsion Power P(V) (Watts)")
    axes[0].set_title(f"Rotary-Wing Propulsion Power vs Speed (0..{aero.v_max:.1f} m/s)")
    axes[0].grid(True)

    axes[1].plot(vs, cost_per_m, color="#10b981", linewidth=2.4)
    axes[1].set_xlabel("Airspeed V (m/s)")
    axes[1].set_ylabel("Energy Cost per Meter (J/m)")
    axes[1].set_title("Propulsion Energy Efficiency vs Cruise Speed")
    axes[1].grid(True)

    fig.tight_layout()
    _save_fig_outputs(fig, save_path, save_pdf=save_pdf)
    plt.close(fig)
    return save_path


def plot_training_convergence(
    csv_map: Dict[str, str],
    save_path: str,
    rolling_window: int = 20,
    save_pdf: bool = False,
) -> Optional[str]:
    """Plots training reward, fleet success %, collisions, and PPO/Critic health from real CSVs."""
    valid_dfs: Dict[str, pd.DataFrame] = {}
    for label, path in csv_map.items():
        if path and os.path.exists(path):
            df = pd.read_csv(path)
            if len(df) > 0:
                valid_dfs[label] = df

    if not valid_dfs:
        return None

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=220)
    ax_ret, ax_succ, ax_col, ax_ev = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    for idx, (label, df) in enumerate(valid_dfs.items()):
        c = PALETTE[idx % len(PALETTE)]
        eps = df["episode"]
        ax_ret.plot(eps, df["episode_reward"], color=c, alpha=0.22, linewidth=0.9)
        ax_ret.plot(eps, _rolling_mean(df["episode_reward"], rolling_window), color=c, linewidth=2.2, label=f"{label} ({rolling_window}-ep MA)")

        ax_succ.plot(eps, _rolling_mean(df["fleet_success"] * 100.0, rolling_window), color=c, linewidth=2.2, label=f"{label} Train MA")
        if "val_fleet_success" in df.columns:
            if "last_val_episode" in df.columns:
                val_rows = df[df["last_val_episode"] > 0].drop_duplicates(subset=["last_val_episode"])
                if not val_rows.empty:
                    ax_succ.plot(val_rows["last_val_episode"], val_rows["val_fleet_success"] * 100.0, color=c, linestyle=":", marker="o", markersize=3, linewidth=1.6, label=f"{label} Held-Out Val")
            else:
                ax_succ.plot(eps, df["val_fleet_success"] * 100.0, color=c, linestyle=":", linewidth=1.6, label=f"{label} Held-Out Val")

        ax_col.plot(eps, _rolling_mean(df["actual_collisions"], rolling_window), color=c, linewidth=2.2, label=f"{label} Actual Colls")
        if "interventions" in df.columns:
            ax_col.plot(eps, _rolling_mean(df["interventions"], rolling_window), color=c, linestyle="--", alpha=0.75, linewidth=1.4, label=f"{label} Interventions")

        if "explained_variance" in df.columns:
            ax_ev.plot(eps, _rolling_mean(df["explained_variance"], rolling_window), color=c, linewidth=2.0, label=f"{label} Critic EV")

    ax_ret.set_title(f"Episode Navigation Return ({rolling_window}-Episode Rolling Mean)")
    ax_ret.set_xlabel("Episode")
    ax_ret.set_ylabel("Total Return")
    ax_ret.grid(True)
    ax_ret.legend(fontsize=8)

    ax_succ.set_title("Fleet Mission Success Rate (%)")
    ax_succ.set_xlabel("Episode")
    ax_succ.set_ylabel("Fleet Success (%)")
    ax_succ.set_ylim(-5, 105)
    ax_succ.grid(True)
    ax_succ.legend(fontsize=8)

    ax_col.set_title("Collisions & Safety Interventions (Rolling Mean)")
    ax_col.set_xlabel("Episode")
    ax_col.set_ylabel("Count per Episode")
    ax_col.grid(True)
    ax_col.legend(fontsize=8)

    ax_ev.set_title("Centralized Critic Explained Variance (EV)")
    ax_ev.set_xlabel("Episode")
    ax_ev.set_ylabel("Explained Variance")
    ax_ev.grid(True)
    ax_ev.legend(fontsize=8)

    fig.tight_layout()
    _save_fig_outputs(fig, save_path, save_pdf=save_pdf)
    plt.close(fig)
    return save_path


def plot_reward_decomposition(
    csv_path: str,
    save_path: str,
    rolling_window: int = 20,
    save_pdf: bool = False,
) -> Optional[str]:
    """Plots individual normalized navigation reward components from a single training CSV."""
    if not csv_path or not os.path.exists(csv_path):
        return None
    df = pd.read_csv(csv_path)
    if len(df) == 0:
        return None

    rew_cols = [c for c in df.columns if c.startswith("rew_")]
    active_cols = [c for c in rew_cols if float(df[c].abs().max()) > 1e-6]
    if not active_cols:
        return None

    fig, ax = plt.subplots(figsize=(12, 5.5), dpi=220)
    eps = df["episode"]
    for idx, col in enumerate(active_cols):
        c = PALETTE[idx % len(PALETTE)]
        ax.plot(eps, _rolling_mean(df[col], rolling_window), color=c, linewidth=1.9, label=col.replace("rew_", ""))

    ax.axhline(0.0, color="#64748b", linewidth=0.9, linestyle="-")
    ax.set_title(f"Navigation Reward Component Decomposition ({rolling_window}-ep Rolling Mean)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Episode Reward Component")
    ax.grid(True)
    ax.legend(ncol=3, fontsize=8.5, loc="best")

    fig.tight_layout()
    _save_fig_outputs(fig, save_path, save_pdf=save_pdf)
    plt.close(fig)
    return save_path


def plot_multi_method_benchmark(
    summary_csv: str,
    save_path: str,
    save_pdf: bool = False,
) -> Optional[str]:
    """Plots comparative multi-method benchmark metrics (Mean +- 95% CI) from benchmark_summary.csv."""
    if not summary_csv or not os.path.exists(summary_csv):
        return None
    df = pd.read_csv(summary_csv)
    if len(df) == 0:
        return None

    labels = list(df["label"])
    x = np.arange(len(labels))

    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=220)

    def _errbar(ax, col_base: str, title: str, ylabel: str, scale: float = 1.0):
        means = pd.to_numeric(df.get(f"{col_base}_mean", 0.0), errors="coerce").fillna(0.0) * scale
        cis = pd.to_numeric(df.get(f"{col_base}_ci95", 0.0), errors="coerce").fillna(0.0) * scale
        ax.errorbar(x, means, yerr=cis, fmt="o-", color="#0284c7", ecolor="#94a3b8", elinewidth=2.0, capsize=4, markersize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(True)

    _errbar(axes[0, 0], "fleet_success_pct", "Fleet Mission Success Rate (Mean ± 95% CI)", "Success (%)")
    _errbar(axes[0, 1], "actual_collisions", "Actual Physical Collisions per Episode (Mean ± 95% CI)", "Collisions")
    _errbar(axes[1, 0], "fleet_propulsion_energy_j", "Fleet Propulsion Energy (Mean ± 95% CI)", "Energy (kJ)", scale=1e-3)
    _errbar(axes[1, 1], "executed_path_length_m", "Executed Fleet Path Length (Mean ± 95% CI)", "Path Length (m)")

    fig.tight_layout()
    _save_fig_outputs(fig, save_path, save_pdf=save_pdf)
    plt.close(fig)
    return save_path


def plot_multi_scenario_comparison(
    multi_csv: str,
    save_path: str,
    save_pdf: bool = False,
) -> Optional[str]:
    """Plots planner/method scaling across 3D obstacle scenarios from multi_scenario_summary.csv."""
    if not multi_csv or not os.path.exists(multi_csv):
        return None
    df = pd.read_csv(multi_csv)
    if len(df) == 0:
        return None

    presets = list(dict.fromkeys(df["preset"]))
    methods = list(dict.fromkeys(df["method"]))
    xp = np.arange(len(presets))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), dpi=220)
    for idx, m in enumerate(methods):
        sub = df[df["method"] == m].set_index("preset").reindex(presets)
        raw_lbl = str(sub["label"].dropna().iloc[0]) if not sub["label"].dropna().empty else m
        label, c, mk = _style_for_method(m, raw_lbl, idx)
        sr = pd.to_numeric(sub["fleet_success_pct_mean"], errors="coerce")
        sr_ci = pd.to_numeric(sub["fleet_success_pct_ci95"], errors="coerce").fillna(0.0)
        plan_ms = pd.to_numeric(sub["global_planning_time_ms_mean"], errors="coerce")
        plan_ci = pd.to_numeric(sub["global_planning_time_ms_ci95"], errors="coerce").fillna(0.0)

        axes[0].errorbar(xp, sr, yerr=sr_ci, fmt=f"{mk}-", color=c, capsize=3, linewidth=2.0, label=label)
        if plan_ms.notna().any():
            axes[1].errorbar(xp, plan_ms, yerr=plan_ci, fmt=f"{mk}-", color=c, capsize=3, linewidth=2.0, label=label)

    for ax in axes:
        ax.set_xticks(xp)
        ax.set_xticklabels(presets, rotation=20, ha="right")
        ax.grid(True)
        ax.legend(fontsize=8)

    axes[0].set_title("Fleet Success Rate Across 3D Airspace Presets")
    axes[0].set_ylabel("Success (%)")
    axes[0].set_ylim(-5, 108)
    axes[1].set_title("Global Path Planning Latency Across Presets")
    axes[1].set_ylabel("Planning Time per Episode (ms)")

    fig.tight_layout()
    _save_fig_outputs(fig, save_path, save_pdf=save_pdf)
    plt.close(fig)
    return save_path


def plot_multi_seed_convergence(
    seed_csv_groups: Dict[str, List[str]],
    save_path: str,
    rolling_window: int = 20,
    save_pdf: bool = False,
) -> Optional[str]:
    """Plots Mean +- 95% CI training curves across multiple seeds per method group."""
    valid_groups: Dict[str, List[pd.DataFrame]] = {}
    for label, paths in seed_csv_groups.items():
        dfs = []
        for p in paths:
            if p and os.path.exists(p):
                df = pd.read_csv(p)
                if len(df) > 0:
                    dfs.append(df)
        if dfs:
            valid_groups[label] = dfs
    if not valid_groups:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=220)
    for idx, (label, dfs) in enumerate(valid_groups.items()):
        c = PALETTE[idx % len(PALETTE)]
        min_len = min(len(d) for d in dfs)
        x = dfs[0]["episode"].iloc[:min_len].to_numpy()
        rew_mat = np.stack([_rolling_mean(d["episode_reward"].iloc[:min_len], rolling_window).to_numpy() for d in dfs], axis=0)
        suc_mat = np.stack([_rolling_mean(d["fleet_success"].iloc[:min_len] * 100.0, rolling_window).to_numpy() for d in dfs], axis=0)
        for ax, mat in ((axes[0], rew_mat), (axes[1], suc_mat)):
            mean_v = mat.mean(axis=0)
            ax.plot(x, mean_v, color=c, linewidth=2.2, label=f"{label} (n={len(dfs)})")
            if len(dfs) >= 2:
                ci_v = 1.96 * mat.std(axis=0, ddof=1) / np.sqrt(len(dfs))
                ax.fill_between(x, mean_v - ci_v, mean_v + ci_v, color=c, alpha=0.18)

    axes[0].set_title(f"Multi-Seed Episode Return (Mean ± 95% CI, MA-{rolling_window})")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Total Return")
    axes[0].grid(True)
    axes[0].legend(fontsize=8.5)

    axes[1].set_title("Multi-Seed Clean Fleet Success (%)")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Fleet Success (%)")
    axes[1].set_ylim(-5, 108)
    axes[1].grid(True)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    _save_fig_outputs(fig, save_path, save_pdf=save_pdf)
    plt.close(fig)
    return save_path


def plot_pareto_navigation_fronts(
    summary_csv: str,
    save_path: str,
    save_pdf: bool = False,
) -> Optional[str]:
    """Plots Navigation Efficiency Pareto Fronts: Success vs Energy and SPL vs Planning Latency."""
    if not summary_csv or not os.path.exists(summary_csv):
        return None
    df = pd.read_csv(summary_csv)
    if len(df) == 0:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300, facecolor="white")
    energy_pts = []
    latency_pts = []
    for idx, row in df.iterrows():
        lbl, c, mk = _style_for_method(row.get("method", f"m{idx}"), row.get("label"), int(idx))
        sr = float(row.get("fleet_success_pct_mean", 0.0) or 0.0)
        energy_kj = float(row.get("fleet_propulsion_energy_j_mean", 0.0) or 0.0) / 1000.0
        spl = float(row.get("spl_mean", 0.0) or 0.0)
        q_raw = pd.to_numeric(row.get("cached_query_time_ms_mean"), errors="coerce")

        axes[0].scatter([energy_kj], [sr], color=c, marker=mk, s=95, label=lbl, zorder=3, edgecolors="white", linewidths=0.7)
        energy_pts.append((energy_kj, sr, lbl, c))
        if pd.notna(q_raw):
            axes[1].scatter([float(q_raw)], [spl], color=c, marker=mk, s=95, label=lbl, zorder=3, edgecolors="white", linewidths=0.7)
            latency_pts.append((float(q_raw), spl, lbl, c))

    axes[0].set_title("Pareto Tradeoff: Fleet Success vs Propulsion Energy")
    axes[0].set_xlabel("Mean Fleet Propulsion Energy (kJ)")
    axes[0].set_ylabel("Clean Fleet Success (%)")
    axes[0].set_ylim(-5, 108)
    axes[0].grid(True)

    axes[1].set_title("Global Planners: SPL vs Cached Query Latency")
    axes[1].set_xlabel("Mean Cached Query Time (ms)")
    axes[1].set_ylabel("SPL (Success weighted by Path Length)")
    axes[1].set_ylim(-0.05, 1.08)
    axes[1].grid(True)

    def _place_non_overlapping_labels(ax, pts):
        if not pts:
            return
        x_lo, x_hi = ax.get_xlim()
        y_lo, y_hi = ax.get_ylim()
        x_span = max(abs(x_hi - x_lo), 1e-6)
        y_span = max(abs(y_hi - y_lo), 1e-6)
        clusters = []
        for x, y, lbl, c in pts:
            placed = False
            for cl in clusters:
                cx, cy = cl[0][0], cl[0][1]
                if abs(x - cx) / x_span < 0.07 and abs(y - cy) / y_span < 0.09:
                    cl.append((x, y, lbl, c))
                    placed = True
                    break
            if not placed:
                clusters.append([(x, y, lbl, c)])
        for cl in clusters:
            cl.sort(key=lambda item: (-item[1], item[2]))
            m = len(cl)
            for k, (x, y, lbl, c) in enumerate(cl):
                on_right = x > (x_lo + 0.72 * x_span)
                dx = -10 if on_right else 10
                ha = "right" if on_right else "left"
                if y < (y_lo + 0.25 * y_span):
                    dy = 8.0 + 13.0 * k
                elif y > (y_hi - 0.25 * y_span):
                    dy = -8.0 - 13.0 * k
                else:
                    dy = ((m - 1) / 2.0 - k) * 14.0
                ax.annotate(
                    lbl,
                    (x, y),
                    textcoords="offset points",
                    xytext=(dx, dy),
                    ha=ha,
                    va="center",
                    fontsize=7.5,
                    color="#0F172A",
                    bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "none", "alpha": 0.80},
                    arrowprops={"arrowstyle": "-", "color": "#94A3B8", "lw": 0.65, "alpha": 0.85},
                    zorder=4,
                )

    _place_non_overlapping_labels(axes[0], energy_pts)
    _place_non_overlapping_labels(axes[1], latency_pts)

    fig.tight_layout()
    _save_fig_outputs(fig, save_path, save_pdf=save_pdf)
    plt.close(fig)
    return save_path


# ---------------------------------------------------------------------------
# CATEGORY-SEPARATED PUBLICATION PLOTS (UNCLUTTERED, SINGLE-PURPOSE)
# ---------------------------------------------------------------------------

def plot_planning_scalability_suite(
    scalability_csv: str,
    fig_dir: str,
    save_pdf: bool = False,
) -> List[str]:
    """Generates Category A global planning scalability figures from planning_scalability_summary.csv."""
    if not scalability_csv or not os.path.exists(scalability_csv):
        return []
    df = pd.read_csv(scalability_csv)
    if len(df) == 0:
        return []

    generated: List[str] = []
    axes_specs = [
        ("distance", "Global Planning Latency vs Route Distance", "Euclidean Start-Goal Distance (m)", "planning_latency_vs_distance.png"),
        ("map_size", "Global Planning Latency vs 3D Airspace Span", "Map Side Length X=Y (m)", "planning_latency_vs_map_size.png"),
        ("density", "Global Planning Latency vs Obstacle Density", "Obstacle Count (200x200x100 m)", "planning_latency_vs_density.png"),
    ]
    for axis_key, title, xlabel, fname in axes_specs:
        sub_ax = df[df["sweep_axis"] == axis_key].copy()
        if len(sub_ax) == 0:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=300, facecolor="white")
        methods = list(dict.fromkeys(sub_ax["method"]))
        for idx, m in enumerate(methods):
            msub = sub_ax[sub_ax["method"] == m].sort_values("sweep_value")
            lbl, col, mk = _style_for_method(m, msub["label"].iloc[0], idx)
            xs = pd.to_numeric(msub["sweep_value"], errors="coerce")
            cq = pd.to_numeric(msub["cached_query_ms_mean"], errors="coerce")
            cq_ci = pd.to_numeric(msub.get("cached_query_ms_ci95", 0.0), errors="coerce").fillna(0.0)
            ct = pd.to_numeric(msub["cold_total_ms_mean"], errors="coerce")
            ct_ci = pd.to_numeric(msub.get("cold_total_ms_ci95", 0.0), errors="coerce").fillna(0.0)

            axes[0].errorbar(xs, cq, yerr=cq_ci, fmt=f"{mk}-", color=col, linewidth=2.1, capsize=3, markersize=6, label=lbl)
            axes[1].errorbar(xs, ct, yerr=ct_ci, fmt=f"{mk}--", color=col, linewidth=2.1, capsize=3, markersize=6, label=lbl)

        axes[0].set_title(f"{title}\n(Cached Graph / Grid Query)")
        axes[1].set_title(f"{title}\n(Cold-Start Prep + Query)")
        for ax in axes:
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Planning Latency (ms)")
            ax.grid(True)
            ax.legend(fontsize=8.5, frameon=True)
        fig.tight_layout()
        out_p = os.path.join(fig_dir, fname)
        _save_fig_outputs(fig, out_p, save_pdf=save_pdf)
        plt.close(fig)
        generated.append(out_p)
    return generated


def plot_cold_start_vs_cached_planning(
    summary_csv: str,
    save_path: str,
    save_pdf: bool = False,
) -> Optional[str]:
    """Grouped bar chart comparing cold-start prep+query vs cached query for global planners only."""
    if not summary_csv or not os.path.exists(summary_csv):
        return None
    df = pd.read_csv(summary_csv)
    if len(df) == 0:
        return None

    df = df.copy()
    df["cached_q"] = pd.to_numeric(df.get("cached_query_time_ms_mean"), errors="coerce")
    df["cold_tot"] = pd.to_numeric(df.get("total_planning_with_prep_ms_mean"), errors="coerce")
    df = df[df["cached_q"].notna()]
    if len(df) == 0:
        return None

    labels, _ = _row_labels_and_colors(df)
    x = np.arange(len(df))
    w = 0.36

    fig, ax = plt.subplots(figsize=(10.5, 5.0), dpi=300, facecolor="white")
    b1 = ax.bar(x - w / 2, df["cold_tot"].fillna(df["cached_q"]), width=w, color="#0284c7", label="Cold-Start Total (Prep + Plan)")
    b2 = ax.bar(x + w / 2, df["cached_q"], width=w, color="#10b981", label="Cached Query (Existing Map Graph/Grid)")

    for rect in list(b1) + list(b2):
        h = rect.get_height()
        if pd.notna(h):
            ax.text(rect.get_x() + rect.get_width() / 2.0, h * 1.02 + 0.5, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylabel("Fleet Global Planning Latency (ms)")
    ax.set_title("Cold-Start vs Cached Global Planning Latency (Non-Global Methods Excluded as N/A)")
    ax.grid(True, axis="y")
    ax.legend(frameon=True, fontsize=8.5)

    fig.tight_layout()
    _save_fig_outputs(fig, save_path, save_pdf=save_pdf)
    plt.close(fig)
    return save_path


def plot_uav_scalability_suite(
    uav_scalability_csv: str,
    fig_dir: str,
    save_pdf: bool = False,
) -> List[str]:
    """Generates Category B multi-UAV scalability line graphs across N in {4, 8, 12}."""
    if not uav_scalability_csv or not os.path.exists(uav_scalability_csv):
        return []
    df = pd.read_csv(uav_scalability_csv)
    if len(df) == 0 or "num_uavs" not in df.columns:
        return []

    df = df.copy()
    df["num_uavs"] = pd.to_numeric(df["num_uavs"], errors="coerce")
    df = df[df["num_uavs"].notna()]
    if len(df) == 0:
        return []

    specs = [
        ("global_planning_time_ms", "Fleet Global Planning Time vs UAV Count", "Total Fleet Planning Time (ms)", "fleet_planning_time_vs_uav_count.png", True),
        ("local_inference_time_ms", "Fleet Local Control Decision Latency vs UAV Count", "Local Decision Time per Step (ms)", "local_decision_latency_vs_uav_count.png", False),
        ("fleet_success_pct", "Collision-Free Fleet Success vs UAV Count", "Fleet Success (%)", "fleet_success_vs_uav_count.png", False),
        ("fleet_mission_completion_time_s", "Fleet Mission Completion Time vs UAV Count", "Completion Time (s)", "mission_completion_time_vs_uav_count.png", False),
    ]
    generated: List[str] = []
    methods = list(dict.fromkeys(df["method"]))

    for col_base, title, ylabel, fname, skip_na in specs:
        fig, ax = plt.subplots(figsize=(8.6, 4.9), dpi=300, facecolor="white")
        plotted = 0
        for idx, m in enumerate(methods):
            sub = df[df["method"] == m].sort_values("num_uavs")
            ys = pd.to_numeric(sub.get(f"{col_base}_mean"), errors="coerce")
            cis = pd.to_numeric(sub.get(f"{col_base}_ci95", 0.0), errors="coerce").fillna(0.0)
            xs = sub["num_uavs"]
            mask = ys.notna()
            if skip_na and not mask.any():
                continue
            if not mask.any():
                continue
            lbl, col, mk = _style_for_method(m, sub["label"].iloc[0], idx)
            ax.errorbar(xs[mask], ys[mask], yerr=cis[mask], fmt=f"{mk}-", color=col, linewidth=2.2, capsize=3, markersize=6.5, label=lbl)
            plotted += 1

        if plotted == 0:
            plt.close(fig)
            continue
        ax.set_xticks(sorted(df["num_uavs"].unique()))
        ax.set_xlabel("Synchronized Fleet Size (Number of UAVs)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if col_base == "fleet_success_pct":
            ax.set_ylim(-5, 108)
        ax.grid(True)
        ax.legend(fontsize=8.5, frameon=True)
        fig.tight_layout()
        out_p = os.path.join(fig_dir, fname)
        _save_fig_outputs(fig, out_p, save_pdf=save_pdf)
        plt.close(fig)
        generated.append(out_p)
    return generated


def plot_arrival_and_fleet_success(
    summary_csv: str,
    save_path: str,
    save_pdf: bool = False,
) -> Optional[str]:
    """Grouped bar chart contrasting Individual UAV Arrival % vs Complete Fleet Success %."""
    if not summary_csv or not os.path.exists(summary_csv):
        return None
    df = pd.read_csv(summary_csv)
    if len(df) == 0:
        return None

    labels, _ = _row_labels_and_colors(df)
    x = np.arange(len(df))
    w = 0.36
    ind = pd.to_numeric(df.get("individual_arrival_pct_mean"), errors="coerce").fillna(0.0)
    ind_ci = pd.to_numeric(df.get("individual_arrival_pct_ci95"), errors="coerce").fillna(0.0)
    flt = pd.to_numeric(df.get("fleet_success_pct_mean"), errors="coerce").fillna(0.0)
    flt_ci = pd.to_numeric(df.get("fleet_success_pct_ci95"), errors="coerce").fillna(0.0)

    fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=300, facecolor="white")
    ax.bar(x - w / 2, ind, yerr=ind_ci, width=w, capsize=3, color="#38bdf8", label="Individual UAV Arrival (%)")
    ax.bar(x + w / 2, flt, yerr=flt_ci, width=w, capsize=3, color="#059669", label="Collision-Free Fleet Success (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=8.5)
    ax.set_ylabel("Success Rate (%)")
    ax.set_ylim(0, 112)
    ax.set_title("Individual UAV Arrival Rate vs Collision-Free Fleet Mission Success")
    ax.grid(True, axis="y")
    ax.legend(frameon=True, fontsize=8.5)

    fig.tight_layout()
    _save_fig_outputs(fig, save_path, save_pdf=save_pdf)
    plt.close(fig)
    return save_path


def plot_path_length_and_spl(
    summary_csv: str,
    save_path: str,
    save_pdf: bool = False,
) -> Optional[str]:
    """Two-panel comparison of Successful-Mission Fleet Path Length and Obstacle-Aware SPL."""
    if not summary_csv or not os.path.exists(summary_csv):
        return None
    df = pd.read_csv(summary_csv)
    if len(df) == 0:
        return None

    labels, colors = _row_labels_and_colors(df)
    x = np.arange(len(df))
    sr_col = "strict_fleet_success_pct_mean" if "strict_fleet_success_pct_mean" in df.columns else "fleet_success_pct_mean"
    sr = pd.to_numeric(df.get(sr_col), errors="coerce").fillna(0.0)
    succ_col = "succ_only_executed_path_length_m_mean" if "succ_only_executed_path_length_m_mean" in df.columns else "executed_path_length_m_mean"
    succ_ci_col = succ_col.replace("_mean", "_ci95")
    plen_raw = pd.to_numeric(df.get(succ_col), errors="coerce")
    plen_ci_raw = pd.to_numeric(df.get(succ_ci_col), errors="coerce").fillna(0.0)
    valid_mask = (sr > 0.0) & plen_raw.notna()
    plen = plen_raw.where(valid_mask, 0.0)
    plen_ci = plen_ci_raw.where(valid_mask, 0.0)

    spl = pd.to_numeric(df.get("spl_mean"), errors="coerce").fillna(0.0)
    spl_ci = pd.to_numeric(df.get("spl_ci95"), errors="coerce").fillna(0.0)

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0), dpi=300, facecolor="white")
    bars0 = axes[0].bar(x, plen, yerr=plen_ci, color=colors, capsize=3)
    top_p = float(max((plen + plen_ci).max(), 1.0)) * 1.18
    axes[0].set_ylim(0.0, top_p)
    for i, bar in enumerate(bars0):
        if bool(valid_mask.iloc[i]):
            h = bar.get_height() + float(plen_ci.iloc[i])
            axes[0].text(bar.get_x() + bar.get_width() / 2.0, h + top_p * 0.015, f"SR={sr.iloc[i]:.0f}%", ha="center", va="bottom", fontsize=7.2, color="#0f172a")
        else:
            axes[0].text(bar.get_x() + bar.get_width() / 2.0, top_p * 0.025, "N/A\n(0% SR)", ha="center", va="bottom", fontsize=7.0, color="#dc2626")
    axes[0].set_title("Successful-Mission Fleet Path Length (Mean ± 95% CI)")
    axes[0].set_ylabel("Total Fleet Distance on Successful Missions (m)")

    axes[1].bar(x, spl, yerr=spl_ci, color=colors, capsize=3)
    axes[1].set_title("Obstacle-Aware SPL (Mean ± 95% CI)")
    axes[1].set_ylabel("SPL [0..1]")
    axes[1].set_ylim(0, 1.08)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=26, ha="right", fontsize=8.2)
        ax.grid(True, axis="y")

    fig.tight_layout()
    _save_fig_outputs(fig, save_path, save_pdf=save_pdf)
    plt.close(fig)
    return save_path


def plot_mission_completion_time(
    summary_csv: str,
    save_path: str,
    save_pdf: bool = False,
) -> Optional[str]:
    """Grouped bar chart of Simulated Mean UAV Arrival Time and Fleet Completion Time (s)."""
    if not summary_csv or not os.path.exists(summary_csv):
        return None
    df = pd.read_csv(summary_csv)
    if len(df) == 0:
        return None

    labels, _ = _row_labels_and_colors(df)
    x = np.arange(len(df))
    w = 0.36
    ind_t = pd.to_numeric(df.get("mean_arrival_time_s_mean"), errors="coerce")
    flt_t = pd.to_numeric(df.get("fleet_mission_completion_time_s_mean"), errors="coerce")
    sr = pd.to_numeric(df.get("fleet_success_pct_mean"), errors="coerce").fillna(0.0)

    fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=300, facecolor="white")
    ax.bar(x - w / 2, ind_t.fillna(0.0), width=w, color="#0284c7", label="Mean Individual Arrival Time (s)")
    ax.bar(x + w / 2, flt_t.fillna(0.0), width=w, color="#7c3aed", label="Fleet Mission Completion Time (s, when 100% arrive)")

    y_peak = max(
        float(ind_t.max()) if ind_t.notna().any() else 0.0,
        float(flt_t.max()) if flt_t.notna().any() else 0.0,
        5.0,
    )
    ax.set_ylim(0.0, y_peak * 1.18)
    for i in range(len(df)):
        if pd.isna(flt_t.iloc[i]):
            ax.text(x[i] + w / 2, y_peak * 0.04, f"N/A\n({sr.iloc[i]:.0f}%)", ha="center", va="bottom", fontsize=7.0, color="#dc2626")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=8.5)
    ax.set_ylabel("Simulated Mission Time (s)")
    ax.set_title("Simulated Flight Arrival & Fleet Mission Completion Time")
    ax.grid(True, axis="y")
    ax.legend(frameon=True, fontsize=8.5)

    fig.tight_layout()
    _save_fig_outputs(fig, save_path, save_pdf=save_pdf)
    plt.close(fig)
    return save_path


def plot_energy_consumption(
    summary_csv: str,
    save_path: str,
    save_pdf: bool = False,
) -> Optional[str]:
    """Propulsion energy bar chart using successful-mission energy when available and annotating Clean Success %."""
    if not summary_csv or not os.path.exists(summary_csv):
        return None
    df = pd.read_csv(summary_csv)
    if len(df) == 0:
        return None

    labels, colors = _row_labels_and_colors(df)
    x = np.arange(len(df))
    sr = pd.to_numeric(df.get("fleet_success_pct_mean"), errors="coerce").fillna(0.0)
    succ_en = pd.to_numeric(df.get("succ_only_fleet_propulsion_energy_j_mean"), errors="coerce") / 1000.0
    succ_ci = pd.to_numeric(df.get("succ_only_fleet_propulsion_energy_j_ci95"), errors="coerce").fillna(0.0) / 1000.0
    # Never reward 0%-success runs for using low energy
    valid_mask = (sr > 0.0) & succ_en.notna()
    plot_vals = succ_en.where(valid_mask, 0.0)
    plot_cis = succ_ci.where(valid_mask, 0.0)

    fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=300, facecolor="white")
    bars = ax.bar(x, plot_vals, yerr=plot_cis, color=colors, capsize=3)
    top_y = float(max(plot_vals.max(), 1.0)) * 1.18
    ax.set_ylim(0, top_y)
    for i, bar in enumerate(bars):
        if bool(valid_mask.iloc[i]):
            h = bar.get_height() + float(plot_cis.iloc[i])
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + top_y * 0.015, f"SR={sr.iloc[i]:.0f}%", ha="center", va="bottom", fontsize=7.5, color="#0f172a")
        else:
            ax.text(bar.get_x() + bar.get_width() / 2.0, top_y * 0.025, "N/A\n(0%)", ha="center", va="bottom", fontsize=7.2, color="#dc2626")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=8.5)
    ax.set_ylabel("Successful-Mission Fleet Energy (kJ)")
    ax.set_title("Fleet Propulsion Energy on Clean Successful Missions (SR Annotated)")
    ax.grid(True, axis="y")

    fig.tight_layout()
    _save_fig_outputs(fig, save_path, save_pdf=save_pdf)
    plt.close(fig)
    return save_path


def plot_scenario_metric_comparison(
    multi_scenario_csv: str,
    metric_col: str,
    ylabel: str,
    title: str,
    save_path: str,
    scale: float = 1.0,
    mask_zero_success: bool = False,
    save_pdf: bool = False,
    key_methods: Tuple[str, ...] = ("astar", "hpa", "astar_orca", "mappo_pure", "hpa_mappo"),
) -> Optional[str]:
    """Grouped bar chart of a key metric across presets/scenarios for primary publication figures."""
    if not multi_scenario_csv or not os.path.exists(multi_scenario_csv):
        return None
    df = pd.read_csv(multi_scenario_csv)
    if len(df) == 0 or "preset" not in df.columns:
        return None

    presets = list(dict.fromkeys(str(p) for p in df["preset"]))
    present_methods = list(dict.fromkeys(str(m) for m in df["method"]))
    methods = [m for m in key_methods if m in present_methods] or present_methods[:5]
    if not presets or not methods:
        return None

    n_p = len(presets)
    n_m = len(methods)
    width = 0.80 / max(1, n_m)
    x = np.arange(n_p)

    fig, ax = plt.subplots(figsize=(max(9.5, 2.2 * n_p), 5.2), dpi=300, facecolor="white")
    max_h = 1.0
    bar_records = []
    for m_idx, m in enumerate(methods):
        sub = df[df["method"] == m]
        raw_lbl = str(sub["label"].iloc[0]) if len(sub) > 0 and "label" in sub.columns else m
        lbl, col, _ = _style_for_method(m, raw_lbl, m_idx)
        ys, cis, srs, valid_flags = [], [], [], []
        for pr in presets:
            row = sub[sub["preset"].astype(str) == pr]
            if len(row) == 0:
                ys.append(0.0); cis.append(0.0); srs.append(0.0); valid_flags.append(False)
                continue
            r0 = row.iloc[0]
            sr = float(pd.to_numeric(r0.get("fleet_success_pct_mean"), errors="coerce") or 0.0)
            val = pd.to_numeric(r0.get(metric_col), errors="coerce")
            ci_col = metric_col.replace("_mean", "_ci95")
            ci = pd.to_numeric(r0.get(ci_col), errors="coerce")
            is_valid = pd.notna(val) and (not mask_zero_success or sr > 0.0)
            y_v = float(val) * scale if is_valid else 0.0
            c_v = float(ci) * scale if (is_valid and pd.notna(ci)) else 0.0
            ys.append(y_v); cis.append(c_v); srs.append(sr); valid_flags.append(is_valid)
            max_h = max(max_h, y_v + c_v)
        offset = (m_idx - (n_m - 1) / 2.0) * width
        bars = ax.bar(x + offset, ys, yerr=cis, width=width * 0.92, color=col, capsize=2.5, label=lbl)
        bar_records.append((bars, valid_flags, srs, cis))

    ax.set_ylim(0, max_h * 1.18)
    if mask_zero_success:
        for bars, vflags, srs, _ in bar_records:
            for b, vf, sr in zip(bars, vflags, srs):
                if not vf:
                    ax.text(b.get_x() + b.get_width() / 2.0, max_h * 0.02, "N/A", ha="center", va="bottom", fontsize=6.5, color="#dc2626", rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(presets, fontsize=9.0)
    ax.set_xlabel("Scenario / Map Topology")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, axis="y")
    ax.legend(fontsize=8.2, frameon=True, ncol=min(3, n_m))

    fig.tight_layout()
    _save_fig_outputs(fig, save_path, save_pdf=save_pdf)
    plt.close(fig)
    return save_path


def plot_local_decision_latency(
    summary_csv: str,
    save_path: str,
    save_pdf: bool = False,
) -> Optional[str]:
    """Horizontal bar chart comparing non-overlapping Local Decision vs SafetyFilter latency per step."""
    if not summary_csv or not os.path.exists(summary_csv):
        return None
    df = pd.read_csv(summary_csv)
    if len(df) == 0:
        return None

    labels, _ = _row_labels_and_colors(df)
    y = np.arange(len(df))
    loc_ms = pd.to_numeric(df.get("local_inference_time_ms_mean"), errors="coerce").fillna(0.0)
    sf_ms = pd.to_numeric(df.get("safety_filter_time_ms_mean"), errors="coerce").fillna(0.0)
    per_uav_ms = pd.to_numeric(df.get("local_decision_per_uav_ms_mean"), errors="coerce").fillna(loc_ms / 4.0)

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=300, facecolor="white")
    axes[0].barh(y, loc_ms, color="#0284c7", label="Local Policy / Controller Decision (Fleet)")
    axes[0].barh(y, sf_ms, left=loc_ms, color="#f59e0b", label="Joint SafetyFilter Verification")
    axes[0].set_title("Fleet Closed-Loop Step Latency (Decision + SafetyFilter)")
    axes[0].set_xlabel("Latency per Simulation Step (ms)")
    axes[0].legend(fontsize=8.0, frameon=True)

    axes[1].barh(y, per_uav_ms, color="#10b981")
    for idx, val in enumerate(per_uav_ms):
        axes[1].text(val * 1.02 + 0.002, y[idx], f"{val:.3f} ms", va="center", fontsize=7.5)
    axes[1].set_title("Per-UAV Local Decision Latency")
    axes[1].set_xlabel("Local Decision Latency per UAV per Step (ms)")

    for ax in axes:
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8.5)
        ax.invert_yaxis()
        ax.grid(True, axis="x")

    fig.tight_layout()
    _save_fig_outputs(fig, save_path, save_pdf=save_pdf)
    plt.close(fig)
    return save_path


def _plot_safety_boxplot(
    episodes_csv: str,
    col: str,
    thresh_val: float,
    thresh_label: str,
    ylabel: str,
    title: str,
    save_path: str,
    save_pdf: bool = False,
) -> Optional[str]:
    if not episodes_csv or not os.path.exists(episodes_csv):
        return None
    df = pd.read_csv(episodes_csv)
    if len(df) == 0 or col not in df.columns:
        return None

    methods = list(dict.fromkeys(df["method"]))
    box_data, labels, colors = [], [], []
    for idx, m in enumerate(methods):
        sub = df[df["method"] == m]
        vals = pd.to_numeric(sub[col], errors="coerce").dropna().to_numpy()
        if len(vals) == 0:
            continue
        raw_lbl = str(sub["label"].iloc[0]) if "label" in sub.columns else m
        lbl, c, _ = _style_for_method(m, raw_lbl, idx)
        box_data.append(vals)
        labels.append(lbl)
        colors.append(c)

    if not box_data:
        return None

    fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=300, facecolor="white")
    bp = ax.boxplot(box_data, patch_artist=True)
    ax.set_xticks(range(1, len(labels) + 1))
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)
    for median in bp["medians"]:
        median.set_color("#0f172a")
        median.set_linewidth(1.8)

    ax.axhline(thresh_val, color="#dc2626", linestyle="--", linewidth=1.6, label=thresh_label)
    ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=8.5)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, axis="y")
    ax.legend(frameon=True, fontsize=8.5)

    fig.tight_layout()
    _save_fig_outputs(fig, save_path, save_pdf=save_pdf)
    plt.close(fig)
    return save_path


def plot_min_inter_uav_separation(
    episodes_csv: str,
    save_path: str,
    d_safe: float = 5.0,
    save_pdf: bool = False,
) -> Optional[str]:
    """Box plot of Minimum Inter-UAV Separation across episodes."""
    return _plot_safety_boxplot(
        episodes_csv=episodes_csv,
        col="min_inter_uav_separation_m",
        thresh_val=d_safe,
        thresh_label=f"Required d_safe ({d_safe:.1f} m)",
        ylabel="Minimum Inter-UAV Separation (m)",
        title="Minimum Inter-UAV Separation Distribution Across Episodes",
        save_path=save_path,
        save_pdf=save_pdf,
    )


def plot_min_obstacle_clearance(
    episodes_csv: str,
    save_path: str,
    obstacle_margin: float = 2.0,
    save_pdf: bool = False,
) -> Optional[str]:
    """Box plot of Minimum 3D Obstacle Surface Clearance across episodes."""
    return _plot_safety_boxplot(
        episodes_csv=episodes_csv,
        col="min_obstacle_clearance_m",
        thresh_val=obstacle_margin,
        thresh_label=f"Safety Margin Threshold ({obstacle_margin:.1f} m)",
        ylabel="Minimum 3D Obstacle Surface Clearance (m)",
        title="Minimum 3D Obstacle Clearance Distribution Across Episodes",
        save_path=save_path,
        save_pdf=save_pdf,
    )


def plot_safety_interventions_and_collisions(
    summary_csv: str,
    save_path: str,
    save_pdf: bool = False,
) -> Optional[str]:
    """Dedicated 3-panel plot of Safety Interventions, Collisions (Phys vs Margin), and Timeout Rate."""
    if not summary_csv or not os.path.exists(summary_csv):
        return None
    df = pd.read_csv(summary_csv)
    if len(df) == 0:
        return None

    labels, _ = _row_labels_and_colors(df)
    x = np.arange(len(df))
    w = 0.36
    iv = pd.to_numeric(df.get("safety_interventions_mean"), errors="coerce").fillna(0.0)
    phys = pd.to_numeric(df.get("physical_collisions_mean"), errors="coerce").fillna(0.0)
    marg = pd.to_numeric(df.get("safety_margin_violations_mean"), errors="coerce").fillna(0.0)
    tout = pd.to_numeric(df.get("deadlock_timeout_pct_mean"), errors="coerce").fillna(0.0)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=300, facecolor="white")
    axes[0].bar(x, iv, color="#f59e0b")
    axes[0].set_title("SafetyFilter Interventions per Episode")
    axes[0].set_ylabel("Interventions")

    axes[1].bar(x - w / 2, phys, width=w, color="#dc2626", label="Physical Collisions")
    axes[1].bar(x + w / 2, marg, width=w, color="#fb923c", label="Margin Violations")
    axes[1].set_title("Actual Collisions vs Safety Margin Violations")
    axes[1].set_ylabel("Mean Count per Episode")
    axes[1].legend(fontsize=8.0, frameon=True)

    axes[2].bar(x, tout, color="#64748b")
    axes[2].set_title("Incomplete / Deadlock-Timeout Rate")
    axes[2].set_ylabel("Timeout Rate (%)")
    axes[2].set_ylim(0, 108)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.0)
        ax.grid(True, axis="y")

    fig.tight_layout()
    _save_fig_outputs(fig, save_path, save_pdf=save_pdf)
    plt.close(fig)
    return save_path


def plot_hpa_mappo_ablation(
    ablation_csv: str,
    save_path: str,
    save_pdf: bool = False,
) -> Optional[str]:
    """Grouped bar ablation isolating HPA* + Pure Pursuit vs HPA* + MAPPO residual modes."""
    if not ablation_csv or not os.path.exists(ablation_csv):
        return None
    df = pd.read_csv(ablation_csv)
    if len(df) == 0:
        return None

    labels = [str(r) for r in df["label"]]
    x = np.arange(len(df))

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.2), dpi=300, facecolor="white")
    panels = [
        (axes[0, 0], "fleet_success_pct_mean", "fleet_success_pct_ci95", "Clean Fleet Success Rate (%)", "Success (%)", 1.0, (0, 110)),
        (axes[0, 1], "spl_mean", "spl_ci95", "SPL (Path Efficiency + Success)", "SPL", 1.0, (0, 1.08)),
        (axes[1, 0], "safety_interventions_mean", "safety_interventions_ci95", "SafetyFilter Interventions per Episode", "Interventions", 1.0, None),
        (axes[1, 1], "fleet_propulsion_energy_j_mean", "fleet_propulsion_energy_j_ci95", "Fleet Propulsion Energy (kJ)", "Energy (kJ)", 1e-3, None),
    ]
    bar_cols = ["#64748b", "#0ea5e9", "#38bdf8", "#f59e0b", "#a855f7", "#059669", "#10b981"]
    use_cols = [bar_cols[i % len(bar_cols)] for i in range(len(df))]

    for ax, col_m, col_ci, title, ylabel, scale, ylim in panels:
        vals = pd.to_numeric(df.get(col_m), errors="coerce").fillna(0.0) * scale
        cis = pd.to_numeric(df.get(col_ci), errors="coerce").fillna(0.0) * scale
        ax.bar(x, vals, yerr=cis, color=use_cols, capsize=3)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=8.0)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        if ylim:
            ax.set_ylim(*ylim)
        ax.grid(True, axis="y")

    fig.suptitle("Ablation: HPA* + Pure Pursuit vs HPA* + MAPPO Residual Policy", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_fig_outputs(fig, save_path, save_pdf=save_pdf)
    plt.close(fig)
    return save_path


def plot_training_time_and_throughput(
    csv_map: Dict[str, str],
    save_path: str,
    save_pdf: bool = False,
) -> Optional[str]:
    """Plots cumulative training wall-clock time and throughput if timing columns exist."""
    valid_dfs: Dict[str, pd.DataFrame] = {}
    for label, path in csv_map.items():
        if path and os.path.exists(path):
            d = pd.read_csv(path)
            if len(d) > 0 and "wall_clock_sec" in d.columns and "env_steps_per_sec" in d.columns:
                valid_dfs[label] = d
    if not valid_dfs:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=300, facecolor="white")
    for idx, (label, d) in enumerate(valid_dfs.items()):
        c = PALETTE[idx % len(PALETTE)]
        eps = d["episode"]
        axes[0].plot(eps, d["wall_clock_sec"], color=c, linewidth=2.0, label=label)
        axes[1].plot(eps, _rolling_mean(d["env_steps_per_sec"], 10), color=c, linewidth=2.0, label=label)

    axes[0].set_title("Cumulative Training Wall-Clock Time")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Wall-Clock Time (s)")
    axes[0].grid(True)
    axes[0].legend(fontsize=8.5, frameon=True)

    axes[1].set_title("Training Environment Throughput (10-ep MA)")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Env Steps / Second")
    axes[1].grid(True)
    axes[1].legend(fontsize=8.5, frameon=True)

    fig.tight_layout()
    _save_fig_outputs(fig, save_path, save_pdf=save_pdf)
    plt.close(fig)
    return save_path
