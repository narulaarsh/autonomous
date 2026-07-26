"""
controller.py
=============
MPC-style Autonomous Choke Controller for a single naturally flowing oil well.

Algorithm Overview
------------------
At each control interval the controller:

1. Receives the latest measurements: Q, WHP, FLP, BHP and current choke.
2. Enumerates candidate choke moves within the ±5%/hr ramp-rate limit.
3. For each candidate, uses the identified ARX models to predict output
   trajectories N steps ahead (the prediction horizon).
4. Eliminates any candidate whose predicted trajectory violates the pressure
   safety constraints at ANY step in the horizon.
5. Among the remaining safe candidates, selects the one that best tracks
   the production target Q_target (minimises |Q_predicted - Q_target| at
   the end of the horizon).
6. If NO candidate is safe (extreme case), applies the smallest absolute
   choke move that maximises Q while least violating constraints (fallback).

Outputs
-------
- next_choke  : float  — recommended choke position [%]
- status      : str    — "tracking" | "max_safe" | "fallback"
- predicted_Q : float  — predicted Q at end of horizon for chosen move
"""

from __future__ import annotations

from collections import deque

import numpy as np

import config as cfg


# ---------------------------------------------------------------------------
# ARX Multi-Step-Ahead Predictor
# ---------------------------------------------------------------------------

class ARXPredictor:
    """
    Wraps an ARX model dict and maintains a rolling history buffer for
    multi-step-ahead prediction.

    Parameters
    ----------
    model : dict
        Output of model_identification.fit_arx().
    """

    def __init__(self, model: dict) -> None:
        self.a   = np.array(model["a"])
        self.b   = np.array(model["b"])
        self.na  = model["na"]
        self.nb  = model["nb"]
        self.nk  = model["nk"]
        max_lag = max(self.na, self.nb + self.nk)
        self._y_buf = deque([0.0] * max_lag, maxlen=max_lag)
        self._u_buf = deque([0.0] * max_lag, maxlen=max_lag)

    def update(self, y_meas: float, u_applied: float) -> None:
        """Push a new measurement and applied input into history buffers."""
        self._y_buf.appendleft(y_meas)
        self._u_buf.appendleft(u_applied)

    def predict(self, u_future: list[float]) -> np.ndarray:
        """
        Predict output trajectory given a sequence of future inputs.

        Parameters
        ----------
        u_future : list[float]
            Planned choke positions for steps k+1, k+2, ..., k+H.

        Returns
        -------
        y_pred : np.ndarray shape (H,)
            Predicted output at each future step.
        """
        H = len(u_future)
        # Working copies of history (most-recent-first)
        y_hist = list(self._y_buf)
        u_hist = list(self._u_buf)

        y_pred = np.zeros(H)
        for h in range(H):
            val = 0.0
            # Output lags — use predicted values for future steps
            for j in range(self.na):
                if j < h:
                    val += self.a[j] * y_pred[h - 1 - j]
                else:
                    idx = j - h
                    val += self.a[j] * (y_hist[idx] if idx < len(y_hist) else 0.0)
            # Input lags with dead time
            for j in range(self.nb):
                # u at step h-nk-j (relative to current)
                rel = h - self.nk - j  # positive → future, negative → history
                if rel >= 0:
                    u_val = u_future[rel] if rel < H else u_future[-1]
                else:
                    idx = -rel - 1
                    u_val = u_hist[idx] if idx < len(u_hist) else 0.0
                val += self.b[j] * u_val
            y_pred[h] = val

        return y_pred

    def initialise(self, y_init: float, u_init: float, n_steps: int = 20) -> None:
        """Fill history buffers as if the system was at (y_init, u_init) for n_steps."""
        for _ in range(n_steps):
            self._y_buf.appendleft(y_init)
            self._u_buf.appendleft(u_init)


# ---------------------------------------------------------------------------
# Constraint Checker
# ---------------------------------------------------------------------------

def is_safe(WHP: float, FLP: float, BHP: float) -> bool:
    """Return True if all pressures are within safe limits."""
    return (
        WHP >= cfg.WHP_MIN and
        FLP >= cfg.FLP_MIN and
        BHP >= cfg.BHP_MIN
    )


def safety_margin(WHP: float, FLP: float, BHP: float) -> float:
    """
    Compute a scalar margin: positive means inside safe region.
    Used as a tiebreaker when multiple candidates have equal Q tracking.
    """
    return min(
        WHP - cfg.WHP_MIN,
        FLP - cfg.FLP_MIN,
        BHP - cfg.BHP_MIN,
    )


# ---------------------------------------------------------------------------
# MPC Controller
# ---------------------------------------------------------------------------

class ChokeController:
    """
    Autonomous MPC-style choke controller.

    Parameters
    ----------
    models : dict[str, dict]
        Fitted ARX models for Q, WHP, FLP, BHP (from model_identification).
    Q_target : float
        Desired production rate [bbl/hr].
    horizon : int
        Prediction horizon in control intervals (hours).
    """

    def __init__(
        self,
        models: dict[str, dict],
        Q_target: float,
        horizon: int = cfg.PREDICTION_HORIZON,
    ) -> None:
        self._horizon = horizon
        self._Q_target = Q_target

        # One predictor per output
        self._predictors: dict[str, ARXPredictor] = {
            name: ARXPredictor(m) for name, m in models.items()
        }

        self._current_choke: float = 0.0
        self._step_count: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def Q_target(self) -> float:
        return self._Q_target

    @Q_target.setter
    def Q_target(self, value: float) -> None:
        self._Q_target = float(value)

    def initialise(
        self,
        Q0: float,
        WHP0: float,
        FLP0: float,
        BHP0: float,
        choke0: float,
    ) -> None:
        """
        Initialise predictor history buffers from the starting conditions.

        Call this once before the first control.step() call.
        """
        self._current_choke = float(np.clip(choke0, cfg.CHOKE_MIN, cfg.CHOKE_MAX))
        inits = {"Q": Q0, "WHP": WHP0, "FLP": FLP0, "BHP": BHP0}
        for name, pred in self._predictors.items():
            pred.initialise(inits[name], self._current_choke)

    def step(
        self,
        Q_meas: float,
        WHP_meas: float,
        FLP_meas: float,
        BHP_meas: float,
    ) -> tuple[float, str, float]:
        """
        Compute the optimal choke position for the next control interval.

        Parameters
        ----------
        Q_meas, WHP_meas, FLP_meas, BHP_meas : float
            Current measurements from the simulator.

        Returns
        -------
        next_choke   : float — recommended choke position [%]
        status       : str   — "tracking" | "max_safe" | "fallback"
        predicted_Q  : float — Q predicted at end of horizon for chosen move
        """
        # Update predictor buffers with latest measurements
        meas = {"Q": Q_meas, "WHP": WHP_meas, "FLP": FLP_meas, "BHP": BHP_meas}
        for name, pred in self._predictors.items():
            pred.update(meas[name], self._current_choke)

        self._step_count += 1

        # Build candidate choke positions (ramp-rate limited)
        candidates = self._enumerate_candidates()

        # Evaluate each candidate
        safe_candidates: list[tuple[float, float, float]] = []   # (choke, pred_Q, margin)
        all_evals: list[tuple[float, float, float]] = []          # (choke, pred_Q, margin)

        for choke_cand in candidates:
            # Build a constant-choke trajectory for the horizon
            u_traj = [choke_cand] * self._horizon

            pred_Q   = self._predictors["Q"].predict(u_traj)[-1]
            pred_WHP = self._predictors["WHP"].predict(u_traj)
            pred_FLP = self._predictors["FLP"].predict(u_traj)
            pred_BHP = self._predictors["BHP"].predict(u_traj)

            # Check safety across the entire horizon
            traj_safe = all(
                is_safe(pred_WHP[h], pred_FLP[h], pred_BHP[h])
                for h in range(self._horizon)
            )

            margin = min(
                min(pred_WHP) - cfg.WHP_MIN,
                min(pred_FLP) - cfg.FLP_MIN,
                min(pred_BHP) - cfg.BHP_MIN,
            )

            all_evals.append((choke_cand, pred_Q, margin))
            if traj_safe:
                safe_candidates.append((choke_cand, pred_Q, margin))

        if safe_candidates:
            # Among safe candidates, minimise |Q_pred - Q_target|
            # Use safety margin as a tiebreaker weighted lightly
            def cost(item: tuple) -> float:
                _, pred_q, margin = item
                tracking_err = abs(pred_q - self._Q_target)
                return tracking_err - cfg.CONSTRAINT_MARGIN_WEIGHT * margin

            best = min(safe_candidates, key=cost)
            next_choke = best[0]
            predicted_Q = best[1]
            status = "tracking" if abs(predicted_Q - self._Q_target) < 2.0 else "max_safe"
        else:
            # Fallback: no fully safe candidate — pick the one with least constraint violation
            # (maximise margin, then maximise Q)
            best = max(all_evals, key=lambda x: (x[2], x[1]))
            next_choke = best[0]
            predicted_Q = best[1]
            status = "fallback"

        self._current_choke = next_choke
        return next_choke, status, predicted_Q

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _enumerate_candidates(self) -> list[float]:
        """
        Return list of feasible choke positions (ramp-rate + absolute limits).
        """
        candidates = []
        for delta in cfg.CANDIDATE_MOVES:
            cand = self._current_choke + float(delta)
            cand = float(np.clip(cand, cfg.CHOKE_MIN, cfg.CHOKE_MAX))
            if cand not in candidates:
                candidates.append(cand)
        return candidates

    @property
    def current_choke(self) -> float:
        return self._current_choke


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from model_identification import load_models, MODEL_PATH
    from simulator import WellSimulator

    if not MODEL_PATH.exists():
        print("No arx_models.json found. Run model_identification.py first.")
        raise SystemExit(1)

    models = load_models()
    ctrl = ChokeController(models, Q_target=120.0)

    sim = WellSimulator(noise=False)
    sim.reset(choke=10.0)
    Q, WHP, FLP, BHP = sim.step(10.0)
    ctrl.initialise(Q, WHP, FLP, BHP, choke0=10.0)

    print("\nController self-test (10 steps from choke=10%, target=120 bbl/hr):")
    print(f"{'Step':>5} {'Choke%':>8} {'Q':>8} {'WHP':>8} {'FLP':>8} {'BHP':>8} {'Status':>12}")
    for i in range(15):
        choke_cmd, status, pred_Q = ctrl.step(Q, WHP, FLP, BHP)
        Q, WHP, FLP, BHP = sim.step(choke_cmd)
        print(f"{i+1:>5} {choke_cmd:>8.1f} {Q:>8.2f} {WHP:>8.1f} {FLP:>8.1f} {BHP:>8.1f} {status:>12}")
