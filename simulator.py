"""
simulator.py
============
Physics-inspired well simulator for a single naturally flowing oil well.

Interface
---------
    sim = WellSimulator(seed=42)
    Q, WHP, FLP, BHP = sim.step(choke_position)

Physics
-------
Steady-state relationships (nonlinear):
    Q_ss(u)   = Q_COEFF_A  * u ^ Q_COEFF_B
    WHP_ss(u) = WHP_CLOSED - WHP_DROP * u
    FLP_ss(u) = FLP_CLOSED - FLP_DROP * u
    BHP_ss(u) = BHP_CLOSED - BHP_DROP * u

Dynamics: first-order exponential lag (Euler discretised at Δt = 1 hr)
    x[k+1] = x[k] + (Δt / τ) * (x_ss[k] - x[k])

Calibration (PRD reference):
    Choke 30% → 40%  ⟹  Q rises ~93.7 → ~107.1 bbl/hr over several hours.
"""

from __future__ import annotations

import numpy as np

import config as cfg


class WellSimulator:
    """
    First-order lag dynamic simulator of a naturally flowing oil well.

    Parameters
    ----------
    seed : int
        Random seed for reproducible Gaussian measurement noise.
    noise : bool
        If False, suppress all measurement noise (useful for identification).
    """

    def __init__(self, seed: int = 42, noise: bool = True) -> None:
        self._rng = np.random.default_rng(seed)
        self._noise = noise

        # Initialise internal states at choke = 0 (well shut-in)
        self._Q_state:   float = self._Q_ss(0.0)
        self._WHP_state: float = self._WHP_ss(0.0)
        self._FLP_state: float = self._FLP_ss(0.0)
        self._BHP_state: float = self._BHP_ss(0.0)

        self._current_choke: float = 0.0

    # ------------------------------------------------------------------
    # Steady-state models
    # ------------------------------------------------------------------

    @staticmethod
    def _Q_ss(u: float) -> float:
        """Steady-state oil flow rate [bbl/hr] — linear fit to real dataset."""
        u_clamped = max(0.0, u)
        return max(0.0, cfg.Q_SLOPE * u_clamped + cfg.Q_INTERCEPT)

    @staticmethod
    def _WHP_ss(u: float) -> float:
        """Steady-state wellhead pressure [psia] — linear fit to real dataset."""
        return max(0.0, cfg.WHP_INTERCEPT - cfg.WHP_SLOPE * u)

    @staticmethod
    def _FLP_ss(u: float) -> float:
        """Steady-state flowline pressure [psia] — linear fit to real dataset."""
        return max(0.0, cfg.FLP_INTERCEPT - cfg.FLP_SLOPE * u)

    @staticmethod
    def _BHP_ss(u: float) -> float:
        """Steady-state bottom hole pressure [psia] — linear fit to real dataset."""
        return max(0.0, cfg.BHP_INTERCEPT - cfg.BHP_SLOPE * u)

    # ------------------------------------------------------------------
    # Euler-discretised first-order lag (Δt = 1 hr)
    # ------------------------------------------------------------------

    @staticmethod
    def _lag_update(state: float, target: float, tau: float) -> float:
        """One Euler step of first-order lag: x += (1/τ)*(target - x)."""
        return state + (1.0 / tau) * (target - state)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def step(self, choke_position: float) -> tuple[float, float, float, float]:
        """
        Advance the simulator by one control interval (1 hour).

        Parameters
        ----------
        choke_position : float
            Desired choke opening in % (clamped to [0, 100] internally).

        Returns
        -------
        Q   : float  — oil flow rate [bbl/hr]
        WHP : float  — wellhead pressure [psia]
        FLP : float  — flowline pressure [psia]
        BHP : float  — bottom hole pressure [psia]
        """
        u = float(np.clip(choke_position, cfg.CHOKE_MIN, cfg.CHOKE_MAX))
        self._current_choke = u

        # Compute new steady-state targets
        q_ss   = self._Q_ss(u)
        whp_ss = self._WHP_ss(u)
        flp_ss = self._FLP_ss(u)
        bhp_ss = self._BHP_ss(u)

        # Update lag states
        self._Q_state   = self._lag_update(self._Q_state,   q_ss,   cfg.TAU_Q)
        self._WHP_state = self._lag_update(self._WHP_state, whp_ss, cfg.TAU_WHP)
        self._FLP_state = self._lag_update(self._FLP_state, flp_ss, cfg.TAU_FLP)
        self._BHP_state = self._lag_update(self._BHP_state, bhp_ss, cfg.TAU_BHP)

        # Add measurement noise
        if self._noise:
            Q   = self._Q_state   + self._rng.normal(0, cfg.NOISE_Q)
            WHP = self._WHP_state + self._rng.normal(0, cfg.NOISE_WHP)
            FLP = self._FLP_state + self._rng.normal(0, cfg.NOISE_FLP)
            BHP = self._BHP_state + self._rng.normal(0, cfg.NOISE_BHP)
        else:
            Q, WHP, FLP, BHP = (
                self._Q_state, self._WHP_state,
                self._FLP_state, self._BHP_state,
            )

        return (
            max(0.0, Q),
            max(0.0, WHP),
            max(0.0, FLP),
            max(0.0, BHP),
        )

    def reset(
        self,
        choke: float = 0.0,
        seed: int | None = None,
        noise: bool | None = None,
    ) -> None:
        """
        Reset simulator states to the steady-state of the given choke opening.

        Parameters
        ----------
        choke : float
            Choke position [%] to initialise the lag states at steady-state.
        seed  : int or None
            If provided, re-seed the random generator.
        noise : bool or None
            If provided, override the noise flag.
        """
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if noise is not None:
            self._noise = noise

        self._current_choke = float(np.clip(choke, cfg.CHOKE_MIN, cfg.CHOKE_MAX))
        self._Q_state   = self._Q_ss(self._current_choke)
        self._WHP_state = self._WHP_ss(self._current_choke)
        self._FLP_state = self._FLP_ss(self._current_choke)
        self._BHP_state = self._BHP_ss(self._current_choke)

    @property
    def steady_state(self) -> dict[str, float]:
        """Return the current steady-state values given the last choke position."""
        u = self._current_choke
        return {
            "Q":   self._Q_ss(u),
            "WHP": self._WHP_ss(u),
            "FLP": self._FLP_ss(u),
            "BHP": self._BHP_ss(u),
        }

    def steady_state_at(self, choke: float) -> dict[str, float]:
        """Return steady-state values for a given choke position."""
        u = float(np.clip(choke, cfg.CHOKE_MIN, cfg.CHOKE_MAX))
        return {
            "Q":   self._Q_ss(u),
            "WHP": self._WHP_ss(u),
            "FLP": self._FLP_ss(u),
            "BHP": self._BHP_ss(u),
        }

    @property
    def current_choke(self) -> float:
        """Last choke position applied to the simulator."""
        return self._current_choke


# ---------------------------------------------------------------------------
# Quick calibration check (run directly to verify PRD reference point)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    sim = WellSimulator(noise=False)
    sim.reset(choke=30.0)

    print("=== Calibration Check: choke 30% → 40% ===")
    print(f"  Steady-state at 30%: Q={sim._Q_ss(30):.2f} bbl/hr  "
          f"(PRD ref ~93.7)")

    # Settle at 30%
    for _ in range(20):
        sim.step(30.0)

    Q_init, *_ = sim.step(30.0)
    print(f"  Q after settling at 30%: {Q_init:.2f} bbl/hr")

    # Step to 40%
    history_Q = [Q_init]
    for i in range(1, 20):
        Q, WHP, FLP, BHP = sim.step(40.0)
        history_Q.append(Q)

    print(f"  Q_ss at 40%: {sim._Q_ss(40.0):.2f} bbl/hr  (PRD ref ~107.1)")
    print(f"  Q after 5 hr at 40%: {history_Q[5]:.2f} bbl/hr")
    print(f"  Q after 10 hr at 40%: {history_Q[10]:.2f} bbl/hr")
    print(f"  Q after 15 hr at 40%: {history_Q[15]:.2f} bbl/hr")

    # Print all constraints
    print("\n=== Steady-state survey ===")
    print(f"{'Choke%':>8} {'Q':>8} {'WHP':>8} {'FLP':>8} {'BHP':>8}")
    for u in [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]:
        ss = sim.steady_state_at(u)
        flag_whp = " !" if ss["WHP"] < cfg.WHP_MIN else ""
        flag_flp = " !" if ss["FLP"] < cfg.FLP_MIN else ""
        flag_bhp = " !" if ss["BHP"] < cfg.BHP_MIN else ""
        print(
            f"{u:>8} {ss['Q']:>8.1f} "
            f"{ss['WHP']:>8.1f}{flag_whp} "
            f"{ss['FLP']:>8.1f}{flag_flp} "
            f"{ss['BHP']:>8.1f}{flag_bhp}"
        )
    print(f"\n  Constraint limits: WHP>{cfg.WHP_MIN}, "
          f"FLP>{cfg.FLP_MIN}, BHP>{cfg.BHP_MIN}")
