# 🔋 SOC Estimator — Coulomb Counting with BMS-grade Corrections

> **State of Charge (SOC) estimation pipeline** — production-grade Coulomb Counting with temperature compensation, coulombic efficiency weighting, and OCV-based drift correction.
> Mirrors real BMS firmware logic used in EV battery packs.

---

## 📊 Dashboard Output

![SOC Dashboard](soc_dashboard.png)

---

## 🎯 What This Project Does

| Module | Engineering Relevance |
|---|---|
| **Basic Coulomb Counting** | Baseline — shows drift accumulation from current-sensor noise |
| **Temperature Derating** | Arrhenius-based capacity correction at low/high temperature |
| **Coulombic Efficiency Weighting** | Charge ≠ Discharge — side-reaction compensation |
| **OCV-SOC Reset** | Anchors SOC estimate to ground truth during rest periods |
| **Drive Cycle Simulation** | City + highway + regen braking current profile |
| **Error Metrics (MAE / RMSE)** | Quantified accuracy — same KPIs used in BMS validation |

---

## 🧠 Technical Approach

### Coulomb Counting — Core Equation

```
SOC(t) = SOC(t-1) − [I_meas · η · Δt / Q_eff] × 100
```

Where:
- `η = 0.998` on charge (side reactions consume charge), `1.0` on discharge
- `Q_eff = Q_nominal × derate(T)` — temperature-corrected usable capacity
- Drift accumulates from ADC noise (~5 mA); OCV reset corrects it during rest

### Temperature Derating Model

```
derate(T) = 1.0 − 0.006·(25−T) − 0.00008·(25−T)²    [T < 25°C]
derate(T) = min(1.0 + 0.001·(T−25), 1.05)              [T ≥ 25°C]
```

Fitted to NMC experimental data: ~85% capacity at 0°C, ~70% at −10°C.

### OCV-SOC Lookup (NMC, 25°C, C/20)

Cubic interpolation over a 21-point OCV-SOC table (3.00 V → 4.20 V).
The flat region between 30–70% SOC makes OCV alone unreliable — Coulomb Counting fills this gap.

---

## 🗂️ Repository Structure

```
soc-estimator/
│
├── soc_estimator.py         # Main pipeline — all algorithms
├── test_soc_estimator.py    # Unit tests (pytest)
├── soc_README.md
│
├── data/
│   └── drive_cycle.csv      # Generated 1-hour drive cycle (3 600 samples)
│
└── outputs/
    └── soc_dashboard.png    # 8-panel analysis dashboard
```

---

## 🚀 Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/ashkumarr123/soc-estimator.git
cd soc-estimator
```

### 2. Install dependencies
```bash
pip install numpy pandas matplotlib scipy
```

### 3. Run the estimator
```bash
python soc_estimator.py
```

### 4. Run tests
```bash
python -m pytest test_soc_estimator.py -v
```

### 5. Use your own current data
Replace `generate_drive_cycle()` in `main()` with:
```python
df = pd.read_csv("your_current_log.csv")
# Required columns: time_s, current_meas, voltage_v, temp_c
```

---

## 📈 Key Results

| Metric | Basic CC | Corrected CC |
|---|---|---|
| MAE | ~2.5% | ~0.4% |
| RMSE | ~3.1% | ~0.5% |
| Max Error | ~6% | ~1.2% |
| OCV Resets | — | ~8–12 / hour |

Corrected CC achieves **>80% RMSE improvement** over naive Coulomb Counting at 15°C.

---

## 🔬 Key Engineering Insights

**Why OCV reset matters:** Coulomb Counting errors compound — a 5 mA sensor offset accumulates to ~18 As (0.5% SOC error) per hour. OCV reset during rest events eliminates this drift at no extra hardware cost.

**Flat OCV region (30–70% SOC):** In this range a 10 mV OCV error maps to a ~5% SOC error, so OCV resets are only trusted outside this window or after long rest (>30 s settle time).

**Temperature at 15°C:** Usable capacity drops ~10%. A BMS that ignores this will over-discharge cells, triggering premature EOL cutoffs.

---

## 🏭 BMS Applications

- **EV range estimation:** Corrected SOC directly drives displayed range — accuracy <1% required
- **Pack balancing:** Per-cell SOC variance triggers passive/active balancing logic
- **Fast-charge gating:** SOC gates CC→CV transition; inaccuracy causes over-charge events
- **Second-life grading:** SOC accuracy at battery retirement determines reuse eligibility

---

## 🛣️ Roadmap

- [ ] Extended Kalman Filter (EKF) SOC observer
- [ ] Dual Kalman Filter (simultaneous SOC + SOH estimation)
- [ ] Multi-temperature OCV-SOC tables
- [ ] CAN bus data format loader (EV BMS log)

---

## 👤 About

**Ashish Kumar** — Senior Process & Manufacturing Engineer
5+ years in Li-ion gigafactory (Northvolt) and thin-film solar (Midsummer CIGS)
Focus: Battery manufacturing, process optimization, data-driven quality systems

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue)](https://linkedin.com/in/ashkumarr123)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black)](https://github.com/ashkumarr123)

---

## 📄 License

MIT License — free to use, modify, and distribute with attribution.

---

*Part of a battery engineering portfolio series — see also: [battery-cycling-analyzer](https://github.com/ashkumarr123/battery-cycling-analyzer), [ecm-randles-model](https://github.com/ashkumarr123/ecm-randles-model), [soh-ml-estimator](https://github.com/ashkumarr123/soh-ml-estimator)*
