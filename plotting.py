"""
plotting.py
===========
Stacked trend-plot utilities for the Autonomous Choke Controller results.

Each scenario produces a 6-panel figure:
  Panel 1 — Oil Flow Rate Q  (target line + actual)
  Panel 2 — Wellhead Pressure WHP    (with WHP_MIN limit line)
  Panel 3 — Flowline Pressure FLP    (with FLP_MIN limit line)
  Panel 4 — Bottom Hole Pressure BHP (with BHP_MIN limit line)
  Panel 5 — Choke Position [%]
  Panel 6 — Controller Status (1=tracking, 0.5=max_safe, 0=fallback)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — saves to file
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches

import config as cfg

# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------
PALETTE = {
    "Q_target": "#2C3E50",      # dark navy dashed
    "Q_actual": "#27AE60",      # green
    "WHP":      "#E67E22",      # orange
    "FLP":      "#8E44AD",      # purple
    "BHP":      "#C0392B",      # red
    "choke":    "#4A90D9",      # blue
    "status":   "#7F8C8D",      # grey
    "limit":    "#E74C3C",      # bright red for limit lines
    "shade":    "#F9EBEA",      # light red for constraint violation shading
}


# ---------------------------------------------------------------------------
# Status encoder helper
# ---------------------------------------------------------------------------

STATUS_MAP = {"tracking": 1.0, "max_safe": 0.5, "fallback": 0.0}


def encode_status(statuses: list[str]) -> np.ndarray:
    return np.array([STATUS_MAP.get(s, 0.5) for s in statuses])


# ---------------------------------------------------------------------------
# Core stacked plot function
# ---------------------------------------------------------------------------

def plot_scenario(
    time: np.ndarray,
    Q_target: np.ndarray | float,
    Q: np.ndarray,
    WHP: np.ndarray,
    FLP: np.ndarray,
    BHP: np.ndarray,
    choke: np.ndarray,
    statuses: list[str],
    title: str,
    save_path: str | Path,
    annotations: list[tuple[float, str]] | None = None,
) -> None:
    """
    Generate the standard 6-panel stacked trend plot for a scenario.

    Parameters
    ----------
    time        : np.ndarray  — time axis [hr]
    Q_target    : array or scalar — target oil rate [bbl/hr]
    Q           : np.ndarray  — actual oil rate [bbl/hr]
    WHP         : np.ndarray  — wellhead pressure [psia]
    FLP         : np.ndarray  — flowline pressure [psia]
    BHP         : np.ndarray  — bottom hole pressure [psia]
    choke       : np.ndarray  — choke position [%]
    statuses    : list[str]   — controller status per step
    title       : str         — figure suptitle
    save_path   : path        — where to write the PNG
    annotations : list of (time, label) tuples to mark on all panels
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    if np.isscalar(Q_target):
        Q_target_arr = np.full_like(Q, float(Q_target))
    else:
        Q_target_arr = np.asarray(Q_target, dtype=float)

    status_arr = encode_status(statuses)

    # ---- Layout -----------------------------------------------------------
    fig = plt.figure(figsize=(20, 10))
    fig.patch.set_facecolor("#F8F9FA")
    fig.suptitle(title, fontsize=15, fontweight="bold", y=0.995, color="#2C3E50")

    gs = gridspec.GridSpec(
        6, 1, hspace=0.55,
        left=0.10, right=0.96, top=0.97, bottom=0.05,
    )
    axes = [fig.add_subplot(gs[i]) for i in range(6)]

    for ax in axes:
        ax.set_facecolor("white")
        ax.grid(True, alpha=0.25, linestyle="--")
        ax.tick_params(labelsize=9)
        ax.set_xlim(time[0], time[-1])

    # ---- Panel 1: Q -------------------------------------------------------
    ax = axes[0]
    ax.plot(time, Q_target_arr, color=PALETTE["Q_target"], lw=1.5,
            ls="--", label="Target Oil Rate", zorder=3)
    ax.fill_between(time, Q, Q_target_arr, alpha=0.08, color=PALETTE["Q_actual"])
    ax.plot(time, Q, color=PALETTE["Q_actual"], lw=2.0, label="Actual Oil Rate (Q)", zorder=4)
    ax.set_ylabel("Oil Rate Q\n[bbl/hr]", fontsize=9, color="#2C3E50")
    ax.legend(fontsize=8, loc="lower right", framealpha=0.8)
    ax.set_title("Actual Oil Rate (Q)  vs  Target Oil Rate", fontsize=9, loc="left", color="#555")

    # ---- Panel 2: WHP -----------------------------------------------------
    ax = axes[1]
    ax.plot(time, WHP, color=PALETTE["WHP"], lw=1.8, label="Wellhead Pressure (WHP)")
    ax.axhline(cfg.WHP_MIN, color=PALETTE["limit"], ls="--", lw=1.2,
               label=f"WHP Min Limit = {cfg.WHP_MIN} psia")
    _shade_violations(ax, time, WHP, cfg.WHP_MIN, below=True)
    ax.set_ylabel("Wellhead Pressure\n[psia]", fontsize=9, color="#2C3E50")
    ax.legend(fontsize=8, loc="lower right", framealpha=0.8)
    ax.set_title("Wellhead Pressure (WHP)", fontsize=9, loc="left", color="#555")

    # ---- Panel 3: FLP -----------------------------------------------------
    ax = axes[2]
    ax.plot(time, FLP, color=PALETTE["FLP"], lw=1.8, label="Flowline Pressure (FLP)")
    ax.axhline(cfg.FLP_MIN, color=PALETTE["limit"], ls="--", lw=1.2,
               label=f"FLP Min Limit = {cfg.FLP_MIN} psia")
    _shade_violations(ax, time, FLP, cfg.FLP_MIN, below=True)
    ax.set_ylabel("Flowline Pressure\n[psia]", fontsize=9, color="#2C3E50")
    ax.legend(fontsize=8, loc="lower right", framealpha=0.8)
    ax.set_title("Flowline Pressure (FLP)", fontsize=9, loc="left", color="#555")

    # ---- Panel 4: BHP -----------------------------------------------------
    ax = axes[3]
    ax.plot(time, BHP, color=PALETTE["BHP"], lw=1.8, label="Bottom Hole Pressure (BHP)")
    ax.axhline(cfg.BHP_MIN, color=PALETTE["limit"], ls="--", lw=1.2,
               label=f"BHP Min Limit = {cfg.BHP_MIN} psia")
    _shade_violations(ax, time, BHP, cfg.BHP_MIN, below=True)
    ax.set_ylabel("Bottom Hole Pressure\n[psia]", fontsize=9, color="#2C3E50")
    ax.legend(fontsize=8, loc="lower right", framealpha=0.8)
    ax.set_title("Bottom Hole Pressure (BHP)", fontsize=9, loc="left", color="#555")

    # ---- Panel 5: Choke ---------------------------------------------------
    ax = axes[4]
    ax.step(time, choke, where="post", color=PALETTE["choke"], lw=2.0, label="Choke Position")
    ax.fill_between(time, choke, step="post", alpha=0.15, color=PALETTE["choke"])
    ax.set_ylim(-2, 105)
    ax.axhline(cfg.CHOKE_MAX, color="grey", ls=":", lw=0.8)
    ax.axhline(cfg.CHOKE_MIN, color="grey", ls=":", lw=0.8)
    ax.set_ylabel("Choke Position [%]", fontsize=9, color="#2C3E50")
    ax.legend(fontsize=8, loc="lower right", framealpha=0.8)
    ax.set_title("Choke Position (%)", fontsize=9, loc="left", color="#555")

    # ---- Panel 6: Controller Status ---------------------------------------
    ax = axes[5]
    status_colors = np.where(
        status_arr >= 1.0, PALETTE["Q_actual"],
        np.where(status_arr >= 0.5, "#F39C12", PALETTE["BHP"])
    )
    ax.bar(time, status_arr, width=0.9, color=status_colors, alpha=0.85)
    ax.set_ylim(-0.05, 1.3)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["Fallback", "Max-Safe", "Tracking"], fontsize=8)
    ax.set_ylabel("Controller\nStatus", fontsize=9, color="#2C3E50")
    ax.set_xlabel("Time [hr]", fontsize=10, color="#2C3E50")
    ax.set_title("Controller Mode", fontsize=9, loc="left", color="#555")

    # Legend for status colours
    patches = [
        mpatches.Patch(color=PALETTE["Q_actual"], label="Tracking"),
        mpatches.Patch(color="#F39C12", label="Max-Safe"),
        mpatches.Patch(color=PALETTE["BHP"], label="Fallback"),
    ]
    ax.legend(handles=patches, fontsize=8, loc="upper right", framealpha=0.8)

    # ---- Vertical annotation lines ----------------------------------------
    if annotations:
        for t_ann, label in annotations:
            for a in axes:
                a.axvline(t_ann, color="#2C3E50", ls="-.", lw=0.9, alpha=0.5)
            axes[0].annotate(
                label, xy=(t_ann, axes[0].get_ylim()[1]),
                xytext=(t_ann + 0.3, axes[0].get_ylim()[1] * 0.97),
                fontsize=7.5, color="#2C3E50",
                arrowprops=dict(arrowstyle="-", color="#2C3E50", lw=0.7),
            )

    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ---------------------------------------------------------------------------
# Helper: shade constraint violations
# ---------------------------------------------------------------------------

def _shade_violations(
    ax: plt.Axes,
    time: np.ndarray,
    values: np.ndarray,
    limit: float,
    below: bool = True,
) -> None:
    """
    Fill the region where values violate the limit with a light red shade.
    below=True means violation is when values < limit.
    """
    if below:
        mask = values < limit
    else:
        mask = values > limit

    if not np.any(mask):
        return

    # Draw as fill_between for the violated intervals
    ax.fill_between(
        time,
        limit,
        values,
        where=mask,
        alpha=0.25,
        color=PALETTE["limit"],
        label="_nolegend_",
        interpolate=True,
    )
