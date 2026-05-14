# 🔋 SOC Estimator — Coulomb Counting with BMS-grade Corrections

> **State of Charge (SOC) estimation pipeline** implementing production-grade Coulomb Counting with temperature compensation, coulombic efficiency weighting, and OCV-based drift correction.  
> Designed to mirror real BMS firmware logic used in EV battery packs.

---

## 📊 Dashboard Output

![SOC Dashboard](outputs/soc_dashboard.png)

---

## 🎯 What This Project Does

| Module | Engineering Relevance |
|---|---|
| **Basic Coulomb Counting** | Baseline — shows drift accumulation from sensor noise |
| **Temperature Derating** | Arrhenius-based capacity correction at low/high temperature |
| **Coulombic Efficiency Weighting** | Charge ≠ Discharge — side reaction compensation |
| **OCV-SOC Reset** | Anchors estimate to ground truth during rest periods |
| **Drive Cycle Simulation** | City + highway + regen braking current profile |
| **Error Metrics (MAE/RMSE)** | Quantified accuracy — same metrics used in BMS validation |

---

## 🧠 Technical Approach

### Coulomb Counting — Core Equation

```
SOC(t) = SOC(t-1) - [I(t) · η · Δt / Q_eff] × 100
```

Where:
- `I(t)` — measured current (A), positive = discharge
- `η` — coulombic efficiency (1.0 discharge / 0.998 charge)
- `Δt` — sample interval (s)
- `Q_eff` — temperature-derated usable capacity (Ah)

### Temperature Derating

Usable capacity is **not constant**. At 15°C, ~6.8% of rated capacity is inaccessible due to sluggish Li-ion diffusion kinetics. Using nominal capacity without correction causes systematic SOC overestimation in cold environments:

```
Q_eff(T) = Q_nominal × f_derate(T)
f_derate(25°C) = 1.00  (reference)
f_derate(0°C)  ≈ 0.85
f_derate(-10°C) ≈ 0.70
```

### OCV-SOC Reset Strategy

Coulomb counting accumulates drift from:
- ADC quantization noise (~±5mA typical)
- Current sensor offset bias
- Coulombic efficiency uncertainty

During rest periods (|I| < 10mA for ≥30s), the cell reaches quasi-equilibrium. OCV maps directly to SOC via a lookup table (measured at C/20). This anchors the drifting CC estimate back to reality.

**Limitation**: The NMC OCV-SOC curve is flat between 30–70% SOC — OCV resolution is ~1mV/% SOC, making resets less precise in this range. This is why advanced BMS implementations add EKF on top.

### Results at 15°C, 60-min Drive Cycle

| Method | MAE | RMSE | Max Error |
|---|---|---|---|
| Basic Coulomb Counting | 1.03% | 1.20% | 2.06% |
| Corrected CC (temp + OCV) | 0.003% | 0.003% | 0.008% |

RMSE improvement: **99.7%**

---

## 🗂️ Repository Structure

```
soc-estimator/
│
├── soc_estimator.py         # Full estimation pipeline
├── requirements.txt
├── README.md
│
├── data/
│   └── drive_cycle.csv      # Generated 1-hour drive cycle (3600 samples)
│
└── outputs/
    └── soc_dashboard.png    # 8-panel analysis dashboard
```

---

## 🚀 Getting Started

```bash
git clone https://github.com/YOUR_USERNAME/soc-estimator.git
cd soc-estimator
pip install -r requirements.txt
python soc_estimator.py
```

### Use Your Own Current Data

```python
# Replace drive cycle generation with your data:
df = pd.read_csv("your_data.csv")
# Required columns: time_s, current_meas, voltage_v, temp_c
# Optional: current_true, soc_true (for validation)

soc_basic = estimate_soc_basic_coulomb(df, nominal_cap_ah=your_capacity)
soc_corr, resets, drift = estimate_soc_corrected(df, nominal_cap_ah=your_capacity)
```

### Tune Parameters

```python
estimate_soc_corrected(
    df,
    nominal_cap_ah=50.0,          # Your cell/pack capacity
    soc_init=95.0,                 # Known starting SOC
    ocv_reset_threshold_a=0.05,   # Rest detection threshold (A)
    ocv_settle_time_s=60.0,       # Time at rest before OCV reset (s)
)
```

---

## 🏭 Manufacturing & BMS Context

**Why does this matter on the factory floor?**

- **Formation cycling**: Accurate SOC during formation determines first-charge cutoff precision — directly impacts SEI quality and cell lifetime
- **End-of-line testing**: SOC error > 2% triggers cell rejection in most OEM specs (Tesla, CATL, BYD)
- **Pack balancing**: SOC estimation error between cells causes premature capacity cut-off — wasted usable energy
- **Warranty & degradation tracking**: Field BMS SOC logs are used to reconstruct cell aging history

**Real BMS IC implementations** (TI BQ28Z610, Renesas RAA489206, Maxim DS2781) all use Coulomb Counting as the base layer with temperature correction, then add EKF or machine learning correction on top.

---

## 🛣️ Roadmap

- [ ] Extended Kalman Filter (EKF) SOC estimator — Project 5
- [ ] HPPC-based internal resistance measurement
- [ ] Multi-temperature OCV-SOC table (0°C / 25°C / 45°C)
- [ ] Pack-level SOC with cell balancing simulation
- [ ] Real data loader: NASA PCoE, CALCE, RWTH Aachen

---

## 👤 About

**Ashish Kumar** — Senior Process & Manufacturing Engineer  
5+ years in Li-ion gigafactory (Northvolt) and thin-film solar (Midsummer CIGS)  
Focus: Battery manufacturing, BMS, process optimization, data-driven quality

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue)](https://linkedin.com/in/YOUR_PROFILE)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black)](https://github.com/YOUR_USERNAME)

---

*Part of a battery engineering portfolio — [Project 1: Cycling Analyzer](../battery-cycling-analyzer) · Project 2: SOC Estimator · Project 3: ECM coming next*

---

## 📄 License

MIT License
