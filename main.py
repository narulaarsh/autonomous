"""
main.py
=======
Entry point for the Autonomous Choke Controller project.

Execution sequence
------------------
1. Run open-loop step tests and identify ARX dynamic models.
2. Run Scenario A: Startup to Target.
3. Run Scenario B: Target Tracking (step change).
4. Run Scenario C: Infeasible Target.
5. Generate and save all 6-panel trend plots to ./plots/.
6. Print consolidated summary table.

Usage
-----
    python main.py

All plots are written to:
    plots/step_test.png
    plots/model_validation.png
    plots/scenario_a.png
    plots/scenario_b.png
    plots/scenario_c.png
"""

from __future__ import annotations

import time as _time
from pathlib import Path

import numpy as np

import config as cfg
from model_identification import run_identification, load_models, MODEL_PATH
from scenarios import run_all, SimResult
from plotting import plot_scenario


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

PLOTS_DIR = Path("plots")


def _save_scenario_plot(result: SimResult, filename: str, annotations=None) -> None:
    plot_scenario(
        time=result.time,
        Q_target=result.Q_target,
        Q=result.Q,
        WHP=result.WHP,
        FLP=result.FLP,
        BHP=result.BHP,
        choke=result.choke,
        statuses=result.statuses,
        title=result.name,
        save_path=PLOTS_DIR / filename,
        annotations=annotations,
    )


def _print_summary_table(results: list[SimResult]) -> None:
    print("\n" + "═" * 75)
    print("  CONSOLIDATED RESULTS SUMMARY")
    print("═" * 75)
    header = f"{'Scenario':<35} {'Final Q':>9} {'Target Q':>9} {'Violations':>11} {'Settle hr':>10}"
    print(header)
    print("─" * 75)
    for r in results:
        r.compute_stats()
        settle_str = f"{r.settling_time:.0f}" if r.settling_time else "N/A"
        print(
            f"  {r.name:<33} "
            f"{r.Q[-1]:>9.2f} "
            f"{r.Q_target[-1]:>9.2f} "
            f"{r.n_violations:>11} "
            f"{settle_str:>10}"
        )
    print("═" * 75)
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = _time.time()

    print("\n" + "█" * 60)
    print("  AUTONOMOUS PRODUCTION CHOKE CONTROLLER")
    print("  Naturally Flowing Oil Well — MPC-Style Control")
    print("█" * 60)

    # ----------------------------------------------------------------
    # Step 1: Model Identification
    # ----------------------------------------------------------------
    print("\n[STEP 1] Open-Loop Step Tests & ARX Model Identification")
    if MODEL_PATH.exists():
        print("  Loading existing ARX models from arx_models.json …")
        models = load_models()
        # Re-generate plots if missing
        if not (PLOTS_DIR / "step_test.png").exists():
            run_identification(plot=True)
    else:
        models = run_identification(plot=True)

    print("\n  ARX model R² values:")
    for name, m in models.items():
        print(f"    {name}: R² = {m['r2']:.4f}")

    # ----------------------------------------------------------------
    # Step 2: Run Scenarios
    # ----------------------------------------------------------------
    print("\n[STEP 2] Running Demonstration Scenarios …")
    res_a, res_b, res_c = run_all(models)

    # ----------------------------------------------------------------
    # Step 3: Generate Scenario Plots
    # ----------------------------------------------------------------
    print("\n[STEP 3] Generating Scenario Plots …")
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    _save_scenario_plot(
        res_a,
        "scenario_a.png",
        annotations=[(0, "Startup")],
    )

    _save_scenario_plot(
        res_b,
        "scenario_b.png",
        annotations=[(cfg.SCENARIO_B["step_time"], "Target ↑")],
    )

    _save_scenario_plot(
        res_c,
        "scenario_c.png",
        annotations=[(0, "Infeasible\nTarget Set")],
    )

    # ----------------------------------------------------------------
    # Step 4: Summary
    # ----------------------------------------------------------------
    print("\n[STEP 4] Summary")
    _print_summary_table([res_a, res_b, res_c])

    elapsed = _time.time() - t0
    print(f"  All done in {elapsed:.1f} seconds.")
    print(f"\n  Plots saved to: {PLOTS_DIR.resolve()}/")
    print("  Files:")
    for f in sorted(PLOTS_DIR.iterdir()):
        size_kb = f.stat().st_size / 1024
        print(f"    {f.name}  ({size_kb:.0f} KB)")

    print("\n  To view the full analysis, open notebook.ipynb in Jupyter.\n")


if __name__ == "__main__":
    main()
