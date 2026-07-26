"""
scenarios.py
============
Simulation loops for the three demonstration scenarios.

Scenario A — Startup to Target
    Well starts at very low choke (10%). Target = 120 bbl/hr.
    Controller ramps choke up, reaching target within safe constraints.

Scenario B — Target Tracking (Step Change)
    Well runs at steady 100 bbl/hr target for 20 hours, then target
    changes to 150 bbl/hr. Controller adapts smoothly.

Scenario C — Infeasible Target
    Target = 250 bbl/hr — physically unachievable within safe constraints.
    Controller recognises infeasibility and settles at max safe rate.

Each function returns a SimResult dataclass for downstream plotting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

import config as cfg
from simulator import WellSimulator
from controller import ChokeController
from model_identification import load_models, MODEL_PATH, run_identification


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class SimResult:
    """Holds time-series results from one scenario simulation."""
    name: str
    time:     np.ndarray
    Q_target: np.ndarray
    Q:        np.ndarray
    WHP:      np.ndarray
    FLP:      np.ndarray
    BHP:      np.ndarray
    choke:    np.ndarray
    statuses: list[str] = field(default_factory=list)

    # Summary statistics (computed post-simulation)
    settling_time: Optional[float] = None    # hr
    max_Q_error:   Optional[float] = None    # bbl/hr
    n_violations:  int = 0                   # steps with any constraint violation

    def compute_stats(self) -> None:
        """Compute and store summary statistics."""
        # Max Q tracking error (last half of run, where settled)
        half = len(self.Q) // 2
        self.max_Q_error = float(np.max(np.abs(self.Q[half:] - self.Q_target[half:])))

        # Number of constraint violations
        self.n_violations = int(np.sum(
            (self.WHP < cfg.WHP_MIN) |
            (self.FLP < cfg.FLP_MIN) |
            (self.BHP < cfg.BHP_MIN)
        ))

        # Settling time: first time Q within ±5 bbl/hr of target and stays there
        target_final = self.Q_target[-1]
        tol = 5.0
        for i, (t, q) in enumerate(zip(self.time, self.Q)):
            if abs(q - target_final) <= tol:
                # Check if it stays there for at least 3 more steps
                window = self.Q[i: i + 3]
                if len(window) == 3 and np.all(np.abs(window - target_final) <= tol * 2):
                    self.settling_time = float(t)
                    break

    def print_summary(self) -> None:
        self.compute_stats()
        print(f"\n  {'─'*50}")
        print(f"  Result: {self.name}")
        print(f"  {'─'*50}")
        print(f"  Duration:          {self.time[-1]:.0f} hr")
        print(f"  Final Q:           {self.Q[-1]:.2f} bbl/hr")
        print(f"  Final Target Q:    {self.Q_target[-1]:.2f} bbl/hr")
        print(f"  Final Choke:       {self.choke[-1]:.1f} %")
        print(f"  Max Q error (2nd half): {self.max_Q_error:.2f} bbl/hr")
        print(f"  Settling time:     {self.settling_time} hr")
        print(f"  Constraint violations: {self.n_violations}")
        print(f"  Controller modes:  "
              f"tracking={self.statuses.count('tracking')}, "
              f"max_safe={self.statuses.count('max_safe')}, "
              f"fallback={self.statuses.count('fallback')}")


# ---------------------------------------------------------------------------
# Generic simulation loop
# ---------------------------------------------------------------------------

def _run_loop(
    sim: WellSimulator,
    ctrl: ChokeController,
    duration: int,
    initial_choke: float,
    target_schedule: list[tuple[int, float]],
    name: str,
) -> SimResult:
    """
    Core closed-loop simulation.

    Parameters
    ----------
    sim              : WellSimulator — initialised at initial_choke
    ctrl             : ChokeController — initialised
    duration         : int — total steps (hours)
    initial_choke    : float — starting choke position [%]
    target_schedule  : list of (step, Q_target) — when to change target
    name             : str — scenario name

    Returns
    -------
    SimResult
    """
    time_arr   = np.zeros(duration)
    Q_arr      = np.zeros(duration)
    WHP_arr    = np.zeros(duration)
    FLP_arr    = np.zeros(duration)
    BHP_arr    = np.zeros(duration)
    choke_arr  = np.zeros(duration)
    target_arr = np.zeros(duration)
    statuses: list[str] = []

    # Sort schedule
    sched = sorted(target_schedule, key=lambda x: x[0])

    def get_target(step: int) -> float:
        tgt = sched[0][1]
        for s, v in sched:
            if step >= s:
                tgt = v
        return tgt

    # Step 0: get initial readings after reset
    Q, WHP, FLP, BHP = sim.step(initial_choke)
    ctrl.initialise(Q, WHP, FLP, BHP, choke0=initial_choke)

    for t in range(duration):
        # Update target
        current_target = get_target(t)
        ctrl.Q_target = current_target

        # Controller decision
        choke_cmd, status, _ = ctrl.step(Q, WHP, FLP, BHP)

        # Apply to simulator
        Q, WHP, FLP, BHP = sim.step(choke_cmd)

        # Log
        time_arr[t]   = t
        Q_arr[t]      = Q
        WHP_arr[t]    = WHP
        FLP_arr[t]    = FLP
        BHP_arr[t]    = BHP
        choke_arr[t]  = choke_cmd
        target_arr[t] = current_target
        statuses.append(status)

    return SimResult(
        name=name,
        time=time_arr,
        Q_target=target_arr,
        Q=Q_arr,
        WHP=WHP_arr,
        FLP=FLP_arr,
        BHP=BHP_arr,
        choke=choke_arr,
        statuses=statuses,
    )


# ---------------------------------------------------------------------------
# Scenario A — Startup to Target
# ---------------------------------------------------------------------------

def run_scenario_a(models: dict) -> SimResult:
    """
    Scenario A: Bring the well from a low-choke startup state to a
    specified production target of 120 bbl/hr.
    """
    scfg = cfg.SCENARIO_A
    print(f"\n{'='*60}")
    print(f"  {scfg['name']}")
    print(f"{'='*60}")
    print(f"  Initial choke: {scfg['initial_choke']}%  |  "
          f"Target Q: {scfg['target_Q']} bbl/hr  |  "
          f"Duration: {scfg['duration']} hr")

    sim = WellSimulator(seed=1, noise=True)
    sim.reset(choke=scfg["initial_choke"])

    # Settle the sim at initial conditions before loop
    for _ in range(5):
        sim.step(scfg["initial_choke"])

    ctrl = ChokeController(models, Q_target=scfg["target_Q"])

    result = _run_loop(
        sim=sim,
        ctrl=ctrl,
        duration=scfg["duration"],
        initial_choke=scfg["initial_choke"],
        target_schedule=[(0, scfg["target_Q"])],
        name=scfg["name"],
    )
    result.print_summary()
    return result


# ---------------------------------------------------------------------------
# Scenario B — Target Tracking (Step Change)
# ---------------------------------------------------------------------------

def run_scenario_b(models: dict) -> SimResult:
    """
    Scenario B: Well operates at 100 bbl/hr initially; at t=20 hr the
    target steps to 150 bbl/hr.
    """
    scfg = cfg.SCENARIO_B
    print(f"\n{'='*60}")
    print(f"  {scfg['name']}")
    print(f"{'='*60}")
    print(f"  Initial choke: {scfg['initial_choke']}%  |  "
          f"Initial target: {scfg['initial_target_Q']} bbl/hr  →  "
          f"{scfg['new_target_Q']} bbl/hr at t={scfg['step_time']} hr")

    sim = WellSimulator(seed=2, noise=True)
    sim.reset(choke=scfg["initial_choke"])

    # Settle at initial conditions
    for _ in range(10):
        sim.step(scfg["initial_choke"])

    ctrl = ChokeController(models, Q_target=scfg["initial_target_Q"])

    target_schedule = [
        (0,                   scfg["initial_target_Q"]),
        (scfg["step_time"],   scfg["new_target_Q"]),
    ]

    result = _run_loop(
        sim=sim,
        ctrl=ctrl,
        duration=scfg["duration"],
        initial_choke=scfg["initial_choke"],
        target_schedule=target_schedule,
        name=scfg["name"],
    )
    result.print_summary()
    return result


# ---------------------------------------------------------------------------
# Scenario C — Infeasible Target
# ---------------------------------------------------------------------------

def run_scenario_c(models: dict) -> SimResult:
    """
    Scenario C: Target of 250 bbl/hr exceeds what the well can deliver
    safely. Controller must settle at max safe production without violating
    any pressure constraint.
    """
    scfg = cfg.SCENARIO_C
    print(f"\n{'='*60}")
    print(f"  {scfg['name']}")
    print(f"{'='*60}")
    print(f"  Initial choke: {scfg['initial_choke']}%  |  "
          f"Infeasible target: {scfg['target_Q']} bbl/hr  |  "
          f"Duration: {scfg['duration']} hr")

    # Determine max-safe production for reference (informational)
    from simulator import WellSimulator as _Sim
    _s = _Sim(noise=False)
    max_safe_Q = 0.0
    max_safe_choke = 0.0
    for u in range(0, 101):
        ss = _s.steady_state_at(float(u))
        if (ss["WHP"] >= cfg.WHP_MIN and
                ss["FLP"] >= cfg.FLP_MIN and
                ss["BHP"] >= cfg.BHP_MIN):
            if ss["Q"] > max_safe_Q:
                max_safe_Q = ss["Q"]
                max_safe_choke = float(u)

    print(f"  Max safe steady-state: Q={max_safe_Q:.1f} bbl/hr "
          f"at choke={max_safe_choke:.0f}%")

    sim = WellSimulator(seed=3, noise=True)
    sim.reset(choke=scfg["initial_choke"])

    for _ in range(5):
        sim.step(scfg["initial_choke"])

    ctrl = ChokeController(models, Q_target=scfg["target_Q"])

    result = _run_loop(
        sim=sim,
        ctrl=ctrl,
        duration=scfg["duration"],
        initial_choke=scfg["initial_choke"],
        target_schedule=[(0, scfg["target_Q"])],
        name=scfg["name"],
    )
    result.print_summary()
    return result


# ---------------------------------------------------------------------------
# Convenience: run all scenarios
# ---------------------------------------------------------------------------

def run_all(models: dict | None = None) -> tuple[SimResult, SimResult, SimResult]:
    """
    Run Scenarios A, B, C and return results.
    If models is None, attempt to load from arx_models.json or re-identify.
    """
    if models is None:
        if MODEL_PATH.exists():
            models = load_models()
        else:
            print("No ARX models found — running identification first …")
            models = run_identification(plot=True)

    res_a = run_scenario_a(models)
    res_b = run_scenario_b(models)
    res_c = run_scenario_c(models)
    return res_a, res_b, res_c


if __name__ == "__main__":
    results = run_all()
    for r in results:
        r.compute_stats()
