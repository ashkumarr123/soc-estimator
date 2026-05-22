"""
SOC Estimator — Coulomb Counting with Corrections
===================================================
Author : Ashish Kumar | Senior Process & Manufacturing Engineer
GitHub : github.com/ashishkumar

Implements State of Charge (SOC) estimation using:
  1. Basic Coulomb Counting (integration of current)
  2. Temperature-compensated capacity correction
  3. Drift correction via OCV-SOC lookup reset
  4. Efficiency-weighted counting (charge vs discharge)
  5. Error analysis vs ground truth

Engineering Context:
  - Coulomb counting is the backbone of every BMS SOC algorithm
  - Drift accumulates from sensor noise + quantization error
  - Temperature derates usable capacity (Peukert + thermal effects)
  - OCV reset anchors the estimate at known rest points

Real BMS chips (TI BQ series, Renesas, Maxim) all use this
as the base layer before EKF/observer corrections are added.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import AutoMinorLocator
from scipy.interpolate import interp1d
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PLOT STYLE
# ─────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor":  "#0e1117",
    "axes.facecolor":    "#161b22",
    "axes.edgecolor":    "#30363d",
    "axes.labelcolor":   "#c9d1d9",
    "axes.titlecolor":   "#f0f6fc",
    "xtick.color":       "#8b949e",
    "ytick.color":       "#8b949e",
    "grid.color":        "#21262d",
    "grid.linestyle":    "--",
    "grid.linewidth":    0.6,
    "text.color":        "#c9d1d9",
    "legend.facecolor":  "#161b22",
    "legend.edgecolor":  "#30363d",
    "font.family":       "monospace",
    "font.size":         9,
})

C = {
    "blue":    "#58a6ff",
    "red":     "#f78166",
    "green":   "#3fb950",
    "yellow":  "#d29922",
    "purple":  "#a371f7",
    "white":   "#f0f6fc",
    "gray":    "#8b949e",
}


# ─────────────────────────────────────────────
# 1. OCV–SOC LOOKUP TABLE
#    NMC cell, 25°C, from CALCE/literature
#    OCV measured at C/20 (quasi-equilibrium)
# ─────────────────────────────────────────────
OCV_SOC_TABLE = {
    # SOC%  : OCV (V)
    0:   3.000,
    5:   3.300,
    10:  3.490,
    15:  3.560,
    20:  3.610,
    25:  3.645,
    30:  3.672,
    35:  3.695,
    40:  3.715,
    45:  3.735,
    50:  3.755,
    55:  3.775,
    60:  3.800,
    65:  3.830,
    70:  3.862,
    75:  3.898,
    80:  3.940,
    85:  3.985,
    90:  4.030,
    95:  4.080,
    100: 4.200,
}

# Build interpolation functions (both directions)
_soc_arr = np.array(list(OCV_SOC_TABLE.keys()), dtype=float)
_ocv_arr = np.array(list(OCV_SOC_TABLE.values()), dtype=float)

ocv_from_soc = interp1d(_soc_arr, _ocv_arr, kind="cubic",
                         bounds_error=False, fill_value=(_ocv_arr[0], _ocv_arr[-1]))
soc_from_ocv = interp1d(_ocv_arr, _soc_arr, kind="cubic",
                         bounds_error=False, fill_value=(_soc_arr[0], _soc_arr[-1]))


# ─────────────────────────────────────────────
# 2. TEMPERATURE DERATING MODEL
#    Usable capacity reduces at low temperature
#    Based on Arrhenius-like empirical model
# ─────────────────────────────────────────────
def temperature_derate_factor(temp_c: float) -> float:
    """
    Returns capacity derate factor at a given temperature.
    Reference = 25°C → factor = 1.0
    At 0°C  → ~85% of rated capacity accessible
    At -10°C → ~70%
    At 40°C  → ~103% (slightly higher kinetics)
    """
    T_ref = 25.0
    if temp_c >= T_ref:
        return min(1.0 + 0.001 * (temp_c - T_ref), 1.05)
    else:
        # Polynomial fit to experimental NMC data
        delta = T_ref - temp_c
        return max(1.0 - 0.006 * delta - 0.00008 * delta**2, 0.60)


# ─────────────────────────────────────────────
# 3. SYNTHETIC DRIVE CYCLE GENERATOR
#    Mimics a real EV drive cycle current profile
#    Includes: city driving, highway, regen braking
# ─────────────────────────────────────────────
def generate_drive_cycle(
    duration_s: int = 3600,
    dt_s: float = 1.0,
    nominal_cap_ah: float = 1.1,
    temp_c: float = 25.0,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generates a synthetic EV-like current profile with:
    - Acceleration bursts (high discharge)
    - Cruise segments (moderate discharge)
    - Regenerative braking (charge pulses)
    - Rest periods (OCV reset opportunities)
    - Sensor noise on current measurement
    """
    rng  = np.random.default_rng(seed)
    n    = int(duration_s / dt_s)
    t    = np.arange(n) * dt_s
    I    = np.zeros(n)   # current (A), positive = discharge

    # --- Build current profile segment by segment
    idx = 0
    while idx < n:
        segment = rng.choice(["city", "highway", "regen", "rest"],
                             p=[0.35, 0.30, 0.20, 0.15])
        seg_len = int(rng.uniform(30, 180))  # 30–180 s segments

        if segment == "city":
            base = rng.uniform(0.3, 0.7) * nominal_cap_ah  # 0.3–0.7C
            profile = base + rng.normal(0, 0.05 * base, seg_len)
        elif segment == "highway":
            base = rng.uniform(0.5, 1.0) * nominal_cap_ah  # 0.5–1C
            profile = base * np.ones(seg_len)
        elif segment == "regen":
            base = -rng.uniform(0.1, 0.3) * nominal_cap_ah  # negative = charging
            profile = base * np.ones(seg_len)
        else:  # rest
            profile = np.zeros(seg_len)

        end = min(idx + seg_len, n)
        I[idx:end] = profile[:end - idx]
        idx = end

    # Add current sensor noise (typical BMS ADC: ±5mA noise)
    I_measured = I + rng.normal(0, 0.005, n)

    # Ground truth SOC (perfect integration)
    cap_ah  = nominal_cap_ah * temperature_derate_factor(temp_c)
    cap_as  = cap_ah * 3600
    soc_true = np.zeros(n)
    soc_true[0] = 90.0  # start at 90% SOC

    for i in range(1, n):
        eta = 0.998 if I[i] > 0 else 1.0   # coulombic efficiency
        dsoc = -(I[i] * eta * dt_s / cap_as) * 100
        soc_true[i] = np.clip(soc_true[i-1] + dsoc, 0, 100)

    # Voltage (OCV + dynamic overpotential)
    r_int = 0.045  # Ω internal resistance
    voltage = ocv_from_soc(soc_true) - I * r_int
    voltage = np.clip(voltage, 2.5, 4.25)

    # Temperature variation over drive cycle (self-heating)
    temp_profile = temp_c + np.abs(I) * 0.8 / nominal_cap_ah  # simplified thermal

    return pd.DataFrame({
        "time_s":       t,
        "current_true": I,
        "current_meas": I_measured,
        "voltage_v":    voltage,
        "soc_true":     soc_true,
        "temp_c":       temp_profile,
    })


# ─────────────────────────────────────────────
# 4. SOC ESTIMATORS
# ─────────────────────────────────────────────

def estimate_soc_basic_coulomb(
    df: pd.DataFrame,
    nominal_cap_ah: float,
    soc_init: float = 90.0,
    dt_s: float = 1.0,
) -> np.ndarray:
    """
    Basic Coulomb Counting — no corrections.
    Uses measured (noisy) current. No temp correction.
    Demonstrates drift accumulation over time.

    SOC(t) = SOC(t-1) - [I_meas * dt / Q_nominal] * 100
    """
    cap_as = nominal_cap_ah * 3600
    soc    = np.zeros(len(df))
    soc[0] = soc_init

    for i in range(1, len(df)):
        dsoc  = -(df.current_meas.iloc[i] * dt_s / cap_as) * 100
        soc[i] = np.clip(soc[i-1] + dsoc, 0, 100)

    return soc


def estimate_soc_corrected(
    df: pd.DataFrame,
    nominal_cap_ah: float,
    soc_init: float = 90.0,
    dt_s: float = 1.0,
    ocv_reset_threshold_a: float = 0.01,  # rest if |I| < 10mA
    ocv_settle_time_s: float = 30.0,      # settle before OCV reset
) -> tuple:
    """
    Corrected Coulomb Counting — production-grade BMS approach:
      1. Temperature-compensated usable capacity
      2. Coulombic efficiency weighting (charge ≠ discharge)
      3. OCV-based SOC reset during rest periods
      4. Drift tracking for diagnostics

    Returns: (soc_array, reset_indices, drift_array)
    """
    temp_avg     = df.temp_c.mean()
    derate       = temperature_derate_factor(temp_avg)
    cap_ah_eff   = nominal_cap_ah * derate
    cap_as       = cap_ah_eff * 3600

    soc          = np.zeros(len(df))
    soc[0]       = soc_init
    drift        = np.zeros(len(df))
    reset_idx    = []
    rest_counter = 0

    for i in range(1, len(df)):
        I     = df.current_meas.iloc[i]
        is_rest = abs(I) < ocv_reset_threshold_a

        if is_rest:
            rest_counter += dt_s
        else:
            rest_counter = 0

        # Coulombic efficiency: discharge = 1.0, charge = 0.998
        eta  = 1.0 if I > 0 else 0.998
        dsoc = -(I * eta * dt_s / cap_as) * 100
        soc_cc = np.clip(soc[i-1] + dsoc, 0, 100)

        # OCV reset: if cell has been at rest long enough
        if rest_counter >= ocv_settle_time_s:
            v_ocv    = df.voltage_v.iloc[i]
            soc_ocv  = float(soc_from_ocv(v_ocv))
            drift[i] = soc_cc - soc_ocv
            soc[i]   = soc_ocv          # trust OCV over CC during rest
            reset_idx.append(i)
            rest_counter = 0            # reset counter to avoid repeated reset
        else:
            soc[i]   = soc_cc
            drift[i] = drift[i-1]       # carry forward last known drift

    return soc, reset_idx, drift


# ─────────────────────────────────────────────
# 5. ERROR METRICS
# ─────────────────────────────────────────────
def compute_metrics(soc_true: np.ndarray, soc_est: np.ndarray) -> dict:
    err  = soc_est - soc_true
    return {
        "MAE":  np.mean(np.abs(err)),
        "RMSE": np.sqrt(np.mean(err**2)),
        "MaxE": np.max(np.abs(err)),
        "MeanBias": np.mean(err),
    }


# ─────────────────────────────────────────────
# 6. VISUALIZATION DASHBOARD
# ─────────────────────────────────────────────
def plot_dashboard(df: pd.DataFrame, soc_basic: np.ndarray,
                   soc_corr: np.ndarray, reset_idx: list,
                   drift: np.ndarray, metrics_basic: dict,
                   metrics_corr: dict):

    t = df.time_s / 60  # minutes

    fig = plt.figure(figsize=(18, 13), constrained_layout=True)
    fig.suptitle(
        "🔋  SOC Estimator Dashboard  ·  Coulomb Counting + OCV Reset + Temp Correction",
        fontsize=13, fontweight="bold", color="#f0f6fc"
    )

    gs = gridspec.GridSpec(4, 3, figure=fig, hspace=0.5, wspace=0.35)

    ax1 = fig.add_subplot(gs[0, :])    # Current profile
    ax2 = fig.add_subplot(gs[1, :])    # SOC comparison (main)
    ax3 = fig.add_subplot(gs[2, 0])    # SOC error
    ax4 = fig.add_subplot(gs[2, 1])    # Drift over time
    ax5 = fig.add_subplot(gs[2, 2])    # OCV-SOC curve
    ax6 = fig.add_subplot(gs[3, 0])    # Temperature profile
    ax8 = fig.add_subplot(gs[3, 1:])   # Metrics table (spans 2 cells)

    # ── Plot 1: Current Profile ───────────────
    ax1.fill_between(t, df.current_true,
                     where=df.current_true >= 0,
                     color=C["red"], alpha=0.4, label="Discharge")
    ax1.fill_between(t, df.current_true,
                     where=df.current_true < 0,
                     color=C["green"], alpha=0.4, label="Regen Charge")
    ax1.plot(t, df.current_true, color=C["white"], lw=0.6, alpha=0.5)
    ax1.axhline(0, color=C["gray"], lw=0.8)
    ax1.set_xlabel("Time (min)")
    ax1.set_ylabel("Current (A)")
    ax1.set_title("Drive Cycle Current Profile — City + Highway + Regen Braking")
    ax1.legend(fontsize=8)
    ax1.grid(True)

    # ── Plot 2: SOC Comparison ────────────────
    ax2.plot(t, df.soc_true,  color=C["white"],  lw=2.2, label="Ground Truth SOC", zorder=5)
    ax2.plot(t, soc_basic,    color=C["red"],    lw=1.4, ls="--", label="Basic CC (drifting)", alpha=0.85)
    ax2.plot(t, soc_corr,     color=C["green"],  lw=1.6, label="Corrected CC (temp + OCV reset)")

    # Mark OCV resets
    if reset_idx:
        reset_t   = t.iloc[reset_idx] if hasattr(t, 'iloc') else t[reset_idx]
        reset_soc = soc_corr[reset_idx]
        ax2.scatter(reset_t, reset_soc,
                    color=C["yellow"], s=30, zorder=6,
                    label=f"OCV Reset ({len(reset_idx)} events)", marker="^")

    ax2.fill_between(t, df.soc_true, soc_corr,
                     alpha=0.08, color=C["green"])
    ax2.set_xlabel("Time (min)")
    ax2.set_ylabel("SOC (%)")
    ax2.set_title("SOC Estimation — Ground Truth vs Basic CC vs Corrected CC")
    ax2.legend(fontsize=8)
    ax2.set_ylim(0, 105)
    ax2.grid(True)

    # ── Plot 3: SOC Error ─────────────────────
    err_basic = soc_basic - df.soc_true
    err_corr  = soc_corr  - df.soc_true
    ax3.plot(t, err_basic, color=C["red"],   lw=1.2, label=f"Basic (RMSE={metrics_basic['RMSE']:.2f}%)")
    ax3.plot(t, err_corr,  color=C["green"], lw=1.2, label=f"Corrected (RMSE={metrics_corr['RMSE']:.2f}%)")
    ax3.axhline(0,  color=C["white"], lw=0.8, ls="--")
    ax3.axhline(2,  color=C["yellow"], lw=0.6, ls=":", alpha=0.6)
    ax3.axhline(-2, color=C["yellow"], lw=0.6, ls=":", alpha=0.6)
    ax3.text(1, 2.2, "±2% BMS target", color=C["yellow"], fontsize=7)
    ax3.set_xlabel("Time (min)")
    ax3.set_ylabel("SOC Error (%)")
    ax3.set_title("Estimation Error")
    ax3.legend(fontsize=7.5)
    ax3.grid(True)

    # ── Plot 4: Drift ─────────────────────────
    ax4.plot(t, drift, color=C["purple"], lw=1.4)
    ax4.fill_between(t, drift, alpha=0.2, color=C["purple"])
    ax4.axhline(0, color=C["gray"], lw=0.8)
    ax4.set_xlabel("Time (min)")
    ax4.set_ylabel("Drift (%SOC)")
    ax4.set_title("CC Drift vs OCV Truth")
    ax4.grid(True)

    # ── Plot 5: OCV-SOC Curve ─────────────────
    soc_range = np.linspace(0, 100, 200)
    ocv_range = ocv_from_soc(soc_range)
    ax5.plot(soc_range, ocv_range, color=C["blue"], lw=2)
    ax5.set_xlabel("SOC (%)")
    ax5.set_ylabel("OCV (V)")
    ax5.set_title("OCV–SOC Lookup (NMC, 25°C)")
    ax5.grid(True)
    # Annotate flat region (hard to estimate SOC from OCV)
    ax5.axvspan(30, 70, alpha=0.08, color=C["yellow"])
    ax5.text(42, 3.55, "Flat region\n(OCV ambiguous)", color=C["yellow"],
             fontsize=7, ha="center")

    # ── Plot 6: Temperature ───────────────────
    ax6.plot(t, df.temp_c, color=C["red"], lw=1.2)
    ax6.fill_between(t, df.temp_c.iloc[0], df.temp_c, alpha=0.15, color=C["red"])
    ax6.set_xlabel("Time (min)")
    ax6.set_ylabel("Temp (°C)")
    ax6.set_title("Cell Temperature (Self-Heating)")
    ax6.grid(True)

    # ── Plot 8: Accuracy Metrics Summary (expanded — spans 2 grid cells) ────
    ax8.axis("off")

    def _imp(base, corr):
        """% improvement: positive = corrected is better."""
        if abs(base) < 1e-9:
            return "—"
        return f"↓ {(1 - abs(corr) / abs(base)) * 100:.0f}%"

    table_data = [
        ["MAE (Mean Abs Error)",
         f"{metrics_basic['MAE']:.3f} %",
         f"{metrics_corr['MAE']:.3f} %",
         _imp(metrics_basic['MAE'], metrics_corr['MAE'])],
        ["RMSE (Root Mean Sq)",
         f"{metrics_basic['RMSE']:.3f} %",
         f"{metrics_corr['RMSE']:.3f} %",
         _imp(metrics_basic['RMSE'], metrics_corr['RMSE'])],
        ["Max Error (peak)",
         f"{metrics_basic['MaxE']:.2f} %",
         f"{metrics_corr['MaxE']:.2f} %",
         _imp(metrics_basic['MaxE'], metrics_corr['MaxE'])],
        ["Mean Bias (signed)",
         f"{metrics_basic['MeanBias']:+.3f} %",
         f"{metrics_corr['MeanBias']:+.3f} %",
         "—"],
    ]
    col_hdr = ["Metric", "Basic CC  ⚠", "Corrected CC  ✓", "Improvement"]

    tbl = ax8.table(
        cellText=table_data,
        colLabels=col_hdr,
        cellLoc="center",
        loc="center",
        colWidths=[0.34, 0.21, 0.24, 0.21],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1.0, 2.6)

    COL_HEADER  = "#1f6feb"   # blue  — header row
    COL_METRIC  = "#21262d"   # dark  — metric name column
    COL_BASIC   = "#2d1b1b"   # red   — Basic CC column
    COL_CORR    = "#1b2d1b"   # green — Corrected CC column
    COL_IMP     = "#1b2533"   # teal  — Improvement column

    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#30363d")
        if r == 0:                          # Header row
            cell.set_facecolor(COL_HEADER)
            cell.set_text_props(color="#ffffff", fontweight="bold")
        elif c == 0:                        # Metric name column
            cell.set_facecolor(COL_METRIC)
            cell.set_text_props(color="#f0f6fc", fontweight="bold")
        elif c == 1:                        # Basic CC column — reddish tint
            cell.set_facecolor(COL_BASIC)
            cell.set_text_props(color=C["red"])
        elif c == 2:                        # Corrected CC column — green tint
            cell.set_facecolor(COL_CORR)
            cell.set_text_props(color=C["green"])
        elif c == 3:                        # Improvement column — teal tint
            cell.set_facecolor(COL_IMP)
            cell.set_text_props(color=C["blue"])

    ax8.set_title("Accuracy Metrics Summary",
                  color="#f0f6fc", fontsize=10, fontweight="bold", pad=8)

    plt.savefig("/home/claude/soc-estimator/outputs/soc_dashboard.png",
                dpi=150, bbox_inches="tight", facecolor="#0e1117")
    print("✅ Dashboard saved → outputs/soc_dashboard.png")


# ─────────────────────────────────────────────
# 7. SUMMARY REPORT
# ─────────────────────────────────────────────
def print_report(df, metrics_basic, metrics_corr, reset_idx, temp_c):
    derate = temperature_derate_factor(temp_c)
    print("\n" + "═" * 58)
    print("  SOC ESTIMATOR — ANALYSIS REPORT")
    print("═" * 58)
    print(f"  Drive cycle duration   : {df.time_s.iloc[-1]/60:.0f} min")
    print(f"  Temperature            : {temp_c}°C")
    print(f"  Capacity derate factor : {derate:.4f}  ({(1-derate)*100:.1f}% loss)")
    print(f"  OCV reset events       : {len(reset_idx)}")
    print()
    print(f"  {'Metric':<20} {'Basic CC':>12} {'Corrected':>12}")
    print(f"  {'-'*44}")
    for key in ["MAE", "RMSE", "MaxE", "MeanBias"]:
        b = metrics_basic[key]
        c = metrics_corr[key]
        print(f"  {key:<20} {b:>11.3f}% {c:>11.3f}%")
    print()
    improvement = (1 - metrics_corr["RMSE"] / metrics_basic["RMSE"]) * 100
    print(f"  RMSE improvement       : {improvement:.1f}%")
    print("═" * 58 + "\n")


# ─────────────────────────────────────────────
# 8. ENTRY POINT
# ─────────────────────────────────────────────
def main():
    NOMINAL_CAP = 1.1   # Ah — NMC 18650 cell
    TEMP_C      = 15.0  # °C — cold environment (shows temp correction impact)
    DURATION_S  = 3600  # 1 hour drive cycle

    print("🔋 SOC Estimator — Starting...")

    # Generate drive cycle
    df = generate_drive_cycle(
        duration_s=DURATION_S,
        nominal_cap_ah=NOMINAL_CAP,
        temp_c=TEMP_C,
    )
    df.to_csv("/home/claude/soc-estimator/data/drive_cycle.csv", index=False)
    print(f"✅ Drive cycle generated: {len(df)} samples ({DURATION_S}s)")

    # --- Run estimators
    soc_basic = estimate_soc_basic_coulomb(df, NOMINAL_CAP)
    soc_corr, reset_idx, drift = estimate_soc_corrected(df, NOMINAL_CAP)

    # --- Metrics
    metrics_basic = compute_metrics(df.soc_true.values, soc_basic)
    metrics_corr  = compute_metrics(df.soc_true.values, soc_corr)

    # --- Report
    print_report(df, metrics_basic, metrics_corr, reset_idx, TEMP_C)

    # --- Dashboard
    plot_dashboard(df, soc_basic, soc_corr, reset_idx, drift,
                   metrics_basic, metrics_corr)

    print("✅ Analysis complete.")


if __name__ == "__main__":
    main()
