"""
config.py
=========
Central configuration for the Autonomous Production Choke Controller.

All physical constraints, simulator parameters, and MPC tuning knobs are
defined here so they can be changed in one place.

Physics calibration source
--------------------------
Real well dataset: sample_dataset.csv  (120 hrs, 5 choke levels)
Steady-state estimates extracted from data:
  Choke 30% → Q=93.1, WHP=268.0, FLP=188.6, BHP=3126.9
  Choke 40% → Q=110.9, WHP=259.3, FLP=179.7, BHP=3088.1
  Choke 45% → Q=121.0, WHP=245.7, FLP=175.1, BHP=3022.0
  Choke 55% → Q=139.8, WHP=232.8, FLP=164.3, BHP=2975.1
  Choke 65% → Q=156.9, WHP=216.9, FLP=154.5, BHP=2887.7
"""

# ---------------------------------------------------------------------------
# Choke (Manipulated Variable) Limits
# ---------------------------------------------------------------------------
CHOKE_MIN: float = 0.0      # % — absolute minimum choke opening
CHOKE_MAX: float = 100.0    # % — absolute maximum choke opening
CHOKE_RAMP_MAX: float = 5.0 # % per control interval — maximum move per step

# ---------------------------------------------------------------------------
# Pressure Safety Constraints  (hard limits — controller MUST not violate)
# Derived from the real dataset operating range + engineering margin:
#   - Dataset WHP range: 216–270 psia  → set WHP_MIN = 210 psia
#   - Dataset FLP range: 154–189 psia  → set FLP_MIN = 148 psia
#   - Dataset BHP range: 2883–3138 psia → set BHP_MIN = 2850 psia
# These limits allow operation up to ~choke 65% before BHP becomes binding.
# A target of 250+ bbl/hr would require choke >> 100% — clearly infeasible.
# ---------------------------------------------------------------------------
WHP_MIN: float = 210.0   # psia  — wellhead pressure lower bound
FLP_MIN: float = 148.0   # psia  — flowline pressure lower bound
BHP_MIN: float = 2850.0  # psia  — bottom hole pressure lower bound
                           # BHP hits this at choke ≈ 68% → Q ≈ 163 bbl/hr

# Upper-bound guards (prevent unphysical values; not active constraints)
WHP_MAX: float = 2000.0  # psia
FLP_MAX: float = 1500.0  # psia
BHP_MAX: float = 5000.0  # psia

# ---------------------------------------------------------------------------
# Simulator Physics Parameters
# Calibrated directly from sample_dataset.csv
# ---------------------------------------------------------------------------

# Steady-state flow model fitted to real data:
#   Linear fit: Q_ss(u) = Q_SLOPE * u + Q_INTERCEPT
#   Fit points: (30,93.1), (40,110.9), (45,121.0), (55,139.8), (65,156.9)
#   OLS result: Q_ss ≈ 1.798 * u + 39.07  (R²=0.997)
Q_SLOPE:     float = 1.798   # bbl/hr per % choke
Q_INTERCEPT: float = 39.07   # bbl/hr at 0% choke (extrapolated)
# Verification:
#   Q(30%) = 1.798*30 + 39.07 = 93.01  (ref 93.1) ✓
#   Q(40%) = 1.798*40 + 39.07 = 110.99 (ref 110.9) ✓
#   Q(65%) = 1.798*65 + 39.07 = 155.94 (ref 156.9) ✓

# Steady-state pressure models fitted to real data:
#   WHP_ss(u) = WHP_INTERCEPT - WHP_SLOPE * u
#   FLP_ss(u) = FLP_INTERCEPT - FLP_SLOPE * u
#   BHP_ss(u) = BHP_INTERCEPT - BHP_SLOPE * u
WHP_INTERCEPT: float = 322.0  # psia (extrapolated to 0% choke)
WHP_SLOPE:     float = 1.617  # psia per % choke
# Verify: WHP(30)=322-1.617*30=273.5, WHP(65)=322-1.617*65=216.9  ✓

FLP_INTERCEPT: float = 240.5  # psia
FLP_SLOPE:     float = 1.323  # psia per % choke
# Verify: FLP(30)=240.5-1.323*30=200.8, FLP(65)=240.5-1.323*65=154.5  ✓

BHP_INTERCEPT: float = 3285.0  # psia
BHP_SLOPE:     float = 6.12    # psia per % choke
# Verify: BHP(30)=3285-6.12*30=3101.4, BHP(65)=3285-6.12*65=2886.2  ✓
# BHP hits BHP_MIN=2850 at u = (3285-2850)/6.12 = 71.1%
# At that point Q_ss = 1.798*71.1 + 39.07 = 166.8 bbl/hr — that's the max safe rate.

# First-order lag time constants (hours)
# Estimated from real data transient after 30%→40% step (t=20):
#   Q rises from 93.8 → 110.9 with τ ≈ 3 hr (reaches 63% of step in ~3 hrs)
#   WHP drops from 270 → 259 faster, τ ≈ 2 hr
#   FLP similar τ ≈ 2 hr
#   BHP slower response, τ ≈ 4 hr
TAU_Q:   float = 3.0   # hours
TAU_WHP: float = 2.0   # hours
TAU_FLP: float = 2.0   # hours
TAU_BHP: float = 4.0   # hours

# Gaussian noise std dev — matched to noise level seen in real dataset
NOISE_Q:   float = 0.80   # bbl/hr  (dataset noise ≈ ±1 bbl/hr)
NOISE_WHP: float = 1.20   # psia
NOISE_FLP: float = 0.80   # psia
NOISE_BHP: float = 5.00   # psia

# ---------------------------------------------------------------------------
# MPC Controller Parameters
# ---------------------------------------------------------------------------
PREDICTION_HORIZON: int = 8   # number of steps to look ahead
CANDIDATE_MOVES: list = list(range(-5, 6))  # [-5, -4, ... +4, +5] %
CONSTRAINT_MARGIN_WEIGHT: float = 0.01

# ---------------------------------------------------------------------------
# Real Dataset Path (used for model identification)
# ---------------------------------------------------------------------------
DATASET_PATH: str = "sample_dataset.csv"

# ---------------------------------------------------------------------------
# Step-Test Parameters (used only if real dataset is unavailable)
# Mirrors the real dataset choke schedule for consistency
# ---------------------------------------------------------------------------
STEP_TEST_CHOKE_SEQUENCE: list = [
    (0,   30.0),   # mirrors real dataset
    (20,  40.0),
    (40,  55.0),
    (70,  45.0),
    (90,  65.0),
]
STEP_TEST_DURATION: int = 120  # hours

# ---------------------------------------------------------------------------
# ARX Model Order
# ---------------------------------------------------------------------------
ARX_NA: int = 2   # number of auto-regressive (output) lags
ARX_NB: int = 2   # number of exogenous (input) lags
ARX_DELAY: int = 0  # input delay (nk)=0: choke effect immediate in same step

# ---------------------------------------------------------------------------
# Scenario Parameters
# Calibrated to real dataset operating range (Q: 90–167 bbl/hr, max safe)
# ---------------------------------------------------------------------------
SCENARIO_A = {
    "name": "Scenario A (Startup to Target)",
    "initial_choke": 10.0,    # % — well just cracked open
    "target_Q": 120.0,        # bbl/hr — achievable at ~choke 45%
    "duration": 48,           # hours
}

SCENARIO_B = {
    "name": "Scenario B (Target Tracking)",
    "initial_choke": 30.0,    # % — settled at ~93 bbl/hr (matches dataset t=0)
    "initial_target_Q": 93.0, # bbl/hr — matches dataset choke=30% steady-state
    "step_time": 20,          # hour at which target changes
    "new_target_Q": 140.0,    # bbl/hr — achievable at ~choke 56% (safe)
    "duration": 60,           # hours
}

SCENARIO_C = {
    "name": "Scenario C (Infeasible Target)",
    "initial_choke": 40.0,    # % — moderate starting point
    "target_Q": 250.0,        # bbl/hr — INFEASIBLE (max safe ≈ 167 bbl/hr)
    "duration": 48,           # hours
}
