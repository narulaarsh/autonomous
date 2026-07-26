"""
model_identification.py
=======================
Open-loop step-test analysis and ARX dynamic model identification.

Steps performed
---------------
1. Run a series of choke step changes against the simulator (noise-free).
2. Collect time-series of [choke, Q, WHP, FLP, BHP].
3. Fit an ARX(na, nb, nk) model for each output via ordinary least squares.
4. Validate fit quality (R² on training data + one-step-ahead predictions).
5. Save identified model parameters to `arx_models.json`.
6. Generate and save step-test and validation plots.

ARX Model Structure (per output y, input u)
-------------------------------------------
    y[k] = a1*y[k-1] + ... + a_na*y[k-na]
           + b1*u[k-nk] + ... + b_nb*u[k-nk-nb+1]
           + e[k]

where na = ARX_NA, nb = ARX_NB, nk = ARX_DELAY from config.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import config as cfg
from simulator import WellSimulator


# ---------------------------------------------------------------------------
# Real dataset loader
# ---------------------------------------------------------------------------

def load_real_dataset(
    path: str = cfg.DATASET_PATH,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """
    Load the real well dataset CSV.

    Columns expected: Time_hr, Choke_pct, OilRate_bbl_hr, WHP_psi, FLP_psi, BHP_psi

    Returns (time, choke, Q, WHP, FLP, BHP) or None if file not found.
    """
    p = Path(path)
    if not p.exists():
        return None
    data = np.genfromtxt(p, delimiter=",", skip_header=1)
    time  = data[:, 0]
    choke = data[:, 1]
    Q     = data[:, 2]
    WHP   = data[:, 3]
    FLP   = data[:, 4]
    BHP   = data[:, 5]
    print(f"  Loaded real dataset: {p}  ({len(time)} rows, "
          f"{int(time[0])}–{int(time[-1])} hrs)")
    print(f"  Choke levels in data: {sorted(set(choke.astype(int)))}%")
    return time, choke, Q, WHP, FLP, BHP


# ---------------------------------------------------------------------------
# Step-test data collection
# ---------------------------------------------------------------------------

def run_step_test(noise: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Run the open-loop step-test sequence defined in config.

    Returns
    -------
    time, choke, Q, WHP, FLP, BHP : np.ndarray  shape (N,)
    """
    sim = WellSimulator(noise=noise)

    # Determine initial choke from the first entry
    first_choke = cfg.STEP_TEST_CHOKE_SEQUENCE[0][1]
    sim.reset(choke=first_choke)

    # Allow initial steady-state to settle (extra 10 hrs before logging)
    for _ in range(10):
        sim.step(first_choke)

    N = cfg.STEP_TEST_DURATION
    time   = np.arange(N, dtype=float)
    choke  = np.zeros(N)
    Q_arr  = np.zeros(N)
    WHP_arr = np.zeros(N)
    FLP_arr = np.zeros(N)
    BHP_arr = np.zeros(N)

    # Build choke schedule
    schedule = sorted(cfg.STEP_TEST_CHOKE_SEQUENCE, key=lambda x: x[0])

    def choke_at(t: int) -> float:
        pos = schedule[0][1]
        for start, val in schedule:
            if t >= start:
                pos = val
        return pos

    for t in range(N):
        u = choke_at(t)
        Q, WHP, FLP, BHP = sim.step(u)
        choke[t]   = u
        Q_arr[t]   = Q
        WHP_arr[t] = WHP
        FLP_arr[t] = FLP
        BHP_arr[t] = BHP

    return time, choke, Q_arr, WHP_arr, FLP_arr, BHP_arr


# ---------------------------------------------------------------------------
# ARX Regression
# ---------------------------------------------------------------------------

def build_arx_regressor(
    y: np.ndarray,
    u: np.ndarray,
    na: int,
    nb: int,
    nk: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build the regression matrix Phi and target vector Y for an ARX model.

    Parameters
    ----------
    y  : output signal, shape (N,)
    u  : input signal,  shape (N,)
    na : number of output lags
    nb : number of input lags
    nk : input dead-time (samples)

    Returns
    -------
    Phi : np.ndarray shape (M, na+nb)
    Y   : np.ndarray shape (M,)
    """
    N = len(y)
    max_lag = max(na, nb + nk)
    M = N - max_lag

    Phi = np.zeros((M, na + nb))
    Y   = np.zeros(M)

    for i in range(M):
        k = i + max_lag
        # Output lags
        for j in range(na):
            Phi[i, j] = y[k - 1 - j]
        # Input lags (with dead time nk)
        for j in range(nb):
            lag_idx = k - nk - j
            Phi[i, na + j] = u[lag_idx] if lag_idx >= 0 else 0.0
        Y[i] = y[k]

    return Phi, Y


def fit_arx(
    y: np.ndarray,
    u: np.ndarray,
    na: int = cfg.ARX_NA,
    nb: int = cfg.ARX_NB,
    nk: int = cfg.ARX_DELAY,
) -> dict:
    """
    Fit an ARX model by ordinary least squares.

    Returns a dict with keys: 'a' (na,), 'b' (nb,), 'na', 'nb', 'nk', 'r2'.
    """
    Phi, Y = build_arx_regressor(y, u, na, nb, nk)
    theta, _, _, _ = np.linalg.lstsq(Phi, Y, rcond=None)
    a = theta[:na]
    b = theta[na:]

    # One-step-ahead prediction on training data
    Y_pred = Phi @ theta
    ss_res = np.sum((Y - Y_pred) ** 2)
    ss_tot = np.sum((Y - np.mean(Y)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    return {"a": a.tolist(), "b": b.tolist(), "na": na, "nb": nb, "nk": nk, "r2": r2}


def identify_all_models(
    choke: np.ndarray,
    Q: np.ndarray,
    WHP: np.ndarray,
    FLP: np.ndarray,
    BHP: np.ndarray,
) -> dict[str, dict]:
    """
    Fit ARX models for each output variable and return a dict of model dicts.
    """
    models = {}
    for name, y in [("Q", Q), ("WHP", WHP), ("FLP", FLP), ("BHP", BHP)]:
        model = fit_arx(y, choke)
        models[name] = model
        print(
            f"  ARX({model['na']},{model['nb']},{model['nk']}) for {name:>3}: "
            f"R² = {model['r2']:.4f}   "
            f"a={[f'{v:.4f}' for v in model['a']]}  "
            f"b={[f'{v:.4f}' for v in model['b']]}"
        )
    return models


# ---------------------------------------------------------------------------
# One-step-ahead simulation for validation plot
# ---------------------------------------------------------------------------

def simulate_arx_osa(
    model: dict,
    y: np.ndarray,
    u: np.ndarray,
) -> np.ndarray:
    """
    Compute one-step-ahead predictions from the ARX model on the data.
    Returns array same length as y (first max_lag values are set to y values).
    """
    na, nb, nk = model["na"], model["nb"], model["nk"]
    a = np.array(model["a"])
    b = np.array(model["b"])
    N = len(y)
    max_lag = max(na, nb + nk)

    y_pred = y.copy()
    for k in range(max_lag, N):
        val = 0.0
        for j in range(na):
            val += a[j] * y[k - 1 - j]
        for j in range(nb):
            lag_idx = k - nk - j
            val += b[j] * (u[lag_idx] if lag_idx >= 0 else 0.0)
        y_pred[k] = val

    return y_pred


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_step_test(
    time: np.ndarray,
    choke: np.ndarray,
    Q: np.ndarray,
    WHP: np.ndarray,
    FLP: np.ndarray,
    BHP: np.ndarray,
    save_path: str | Path = "plots/step_test.png",
) -> None:
    """Plot the open-loop step-test responses (5 stacked panels)."""
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(14, 12))
    fig.suptitle("Open-Loop Step-Test Responses", fontsize=14, fontweight="bold", y=0.98)

    gs = gridspec.GridSpec(5, 1, hspace=0.55)
    axes = [fig.add_subplot(gs[i]) for i in range(5)]

    data = [
        (choke,  "Choke Position",       "%",      "#4A90D9", None,       None),
        (Q,      "Oil Flow Rate (Q)",     "bbl/hr", "#27AE60", None,       None),
        (WHP,    "Wellhead Pressure",     "psia",   "#E67E22", cfg.WHP_MIN, "WHP_MIN"),
        (FLP,    "Flowline Pressure",     "psia",   "#8E44AD", cfg.FLP_MIN, "FLP_MIN"),
        (BHP,    "Bottom Hole Pressure",  "psia",   "#C0392B", cfg.BHP_MIN, "BHP_MIN"),
    ]

    for ax, (arr, title, unit, color, limit, limit_label) in zip(axes, data):
        ax.plot(time, arr, color=color, lw=1.8, label=title)
        if limit is not None:
            ax.axhline(limit, color="red", ls="--", lw=1.2, label=f"{limit_label} = {limit}")
            ax.legend(fontsize=8, loc="upper right")
        ax.set_ylabel(f"{title}\n[{unit}]", fontsize=9)
        ax.set_xlim(time[0], time[-1])
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=8)

    axes[-1].set_xlabel("Time [hr]", fontsize=10)

    # Mark step change times on all axes
    step_times = [s[0] for s in cfg.STEP_TEST_CHOKE_SEQUENCE]
    for ax in axes:
        for st in step_times:
            ax.axvline(st, color="grey", ls=":", lw=0.8, alpha=0.6)

    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path}")


def plot_model_validation(
    time: np.ndarray,
    choke: np.ndarray,
    actuals: dict[str, np.ndarray],
    models: dict[str, dict],
    save_path: str | Path = "plots/model_validation.png",
) -> None:
    """
    Plot actual vs. one-step-ahead predicted for each output variable.
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    outputs = list(actuals.keys())
    units   = {"Q": "bbl/hr", "WHP": "psia", "FLP": "psia", "BHP": "psia"}
    colors  = {"Q": "#27AE60", "WHP": "#E67E22", "FLP": "#8E44AD", "BHP": "#C0392B"}

    fig, axes = plt.subplots(len(outputs), 1, figsize=(14, 10), sharex=True)
    fig.suptitle("ARX Model Validation — One-Step-Ahead Predictions",
                 fontsize=13, fontweight="bold")

    for ax, name in zip(axes, outputs):
        y = actuals[name]
        y_pred = simulate_arx_osa(models[name], y, choke)
        r2 = models[name]["r2"]
        ax.plot(time, y, color=colors[name], lw=1.5, label="Actual", alpha=0.9)
        ax.plot(time, y_pred, color="black", lw=1.0, ls="--",
                label=f"ARX prediction (R²={r2:.3f})")
        ax.set_ylabel(f"{name} [{units[name]}]", fontsize=9)
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=8)

    axes[-1].set_xlabel("Time [hr]", fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ---------------------------------------------------------------------------
# Save / load models
# ---------------------------------------------------------------------------

MODEL_PATH = Path("arx_models.json")


def save_models(models: dict[str, dict], path: Path = MODEL_PATH) -> None:
    with open(path, "w") as f:
        json.dump(models, f, indent=2)
    print(f"  Models saved to {path}")


def load_models(path: Path = MODEL_PATH) -> dict[str, dict]:
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Main identification routine
# ---------------------------------------------------------------------------

def run_identification(plot: bool = True) -> dict[str, dict]:
    """
    Run the full identification pipeline:
    1. Try to load the real dataset (sample_dataset.csv).
       If unavailable, fall back to synthetic step tests.
    2. Fit ARX models.
    3. Save models and plots.

    Returns the fitted models dict.
    """
    print("\n" + "=" * 60)
    print("  OPEN-LOOP STEP TEST & MODEL IDENTIFICATION")
    print("=" * 60)

    print("\n[1/3] Loading data for identification …")
    real = load_real_dataset()
    if real is not None:
        time, choke, Q, WHP, FLP, BHP = real
        data_source = "Real dataset (sample_dataset.csv)"
    else:
        print("  Real dataset not found — running synthetic step tests …")
        time, choke, Q, WHP, FLP, BHP = run_step_test(noise=False)
        data_source = "Synthetic step test (simulator)"
        print(f"  Collected {len(time)} samples over {cfg.STEP_TEST_DURATION} hours")

    print(f"  Data source: {data_source}")
    print(f"  Q range: {Q.min():.1f} – {Q.max():.1f} bbl/hr")
    print(f"  WHP range: {WHP.min():.1f} – {WHP.max():.1f} psia")
    print(f"  BHP range: {BHP.min():.1f} – {BHP.max():.1f} psia")

    print("\n[2/3] Fitting ARX models …")
    models = identify_all_models(choke, Q, WHP, FLP, BHP)
    # Record which data source was used
    for m in models.values():
        m["data_source"] = data_source

    print("\n[3/3] Saving models and plots …")
    save_models(models)

    if plot:
        plot_step_test(time, choke, Q, WHP, FLP, BHP)
        actuals = {"Q": Q, "WHP": WHP, "FLP": FLP, "BHP": BHP}
        plot_model_validation(time, choke, actuals, models)

    print("\n  Identification complete.")
    return models


if __name__ == "__main__":
    run_identification(plot=True)
