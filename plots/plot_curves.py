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
    "font.sans-serif": ["DejaVu Sans", "Arial", "sans-serif"],
    "axes.edgecolor": "#334155",
    "axes.linewidth": 1.0,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.alpha": 0.75,
})

PALETTE = ["#0284c7", "#10b981", "#f59e0b", "#8b5cf6", "#ef4444", "#06b6d4", "#ec4899", "#64748b", "#84cc16", "#f97316"]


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
        c = PALETTE[idx % len(PALETTE)]
        sub = df[df["method"] == m].set_index("preset").reindex(presets)
        label = str(sub["label"].dropna().iloc[0]) if not sub["label"].dropna().empty else m
        sr = pd.to_numeric(sub["fleet_success_pct_mean"], errors="coerce")
        sr_ci = pd.to_numeric(sub["fleet_success_pct_ci95"], errors="coerce").fillna(0.0)
        plan_ms = pd.to_numeric(sub["global_planning_time_ms_mean"], errors="coerce")
        plan_ci = pd.to_numeric(sub["global_planning_time_ms_ci95"], errors="coerce").fillna(0.0)

        axes[0].errorbar(xp, sr, yerr=sr_ci, fmt="o-", color=c, capsize=3, linewidth=2.0, label=label)
        axes[1].errorbar(xp, plan_ms, yerr=plan_ci, fmt="s-", color=c, capsize=3, linewidth=2.0, label=label)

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

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=220)
    for idx, row in df.iterrows():
        c = PALETTE[int(idx) % len(PALETTE)]
        lbl = str(row.get("label", row.get("method", f"m{idx}")))
        sr = float(row.get("fleet_success_pct_mean", 0.0) or 0.0)
        energy_kj = float(row.get("fleet_propulsion_energy_j_mean", 0.0) or 0.0) / 1000.0
        spl = float(row.get("spl_mean", 0.0) or 0.0)
        query_ms = float(row.get("cached_query_time_ms_mean", 0.0) or 0.0)

        axes[0].scatter([energy_kj], [sr], color=c, s=90, label=lbl, zorder=3)
        axes[0].annotate(lbl[:16], (energy_kj, sr), textcoords="offset points", xytext=(5, 4), fontsize=7.5)
        axes[1].scatter([query_ms], [spl], color=c, s=90, label=lbl, zorder=3)
        axes[1].annotate(lbl[:16], (query_ms, spl), textcoords="offset points", xytext=(5, 4), fontsize=7.5)

    axes[0].set_title("Pareto Tradeoff: Fleet Success vs Propulsion Energy")
    axes[0].set_xlabel("Mean Fleet Propulsion Energy (kJ)")
    axes[0].set_ylabel("Clean Fleet Success (%)")
    axes[0].set_ylim(-5, 108)
    axes[0].grid(True)

    axes[1].set_title("Navigation Efficiency: SPL vs Planning Query Latency")
    axes[1].set_xlabel("Mean Cached Query Time (ms)")
    axes[1].set_ylabel("SPL (Success weighted by Path Length)")
    axes[1].set_ylim(-0.05, 1.08)
    axes[1].grid(True)

    fig.tight_layout()
    _save_fig_outputs(fig, save_path, save_pdf=save_pdf)
    plt.close(fig)
    return save_path
