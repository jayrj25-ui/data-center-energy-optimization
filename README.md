<div align="center">

# ⚡ Data Center Energy Management Optimization Framework

**A rolling-horizon, two-stage LP framework for renewable-powered data centers —
jointly scheduling server consolidation, workload deferral, UPS battery arbitrage,
and solar self-consumption across a full year of hourly operation.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Solver](https://img.shields.io/badge/Solver-HiGHS-blue)](https://highs.dev/)
[![CVXPY](https://img.shields.io/badge/Built%20with-CVXPY-6E56CF)](https://www.cvxpy.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status](https://img.shields.io/badge/status-research%20prototype-orange)]()

[Overview](#overview) • [Key Results](#key-results) • [Methodology](#methodology) • [Quickstart](#quickstart) • [Repo Structure](#repository-structure) • [Report](#full-report) • [Citation](#citation)

</div>

---

## Overview

Data centers already account for **1–1.5% of global electricity demand**, and that share is growing fast with AI-training and cloud workloads. Most published energy-management models optimize a single objective (usually cost *or* energy) — and a common subset that *does* attempt multi-objective optimization contains a subtle bug: modeling cooling efficiency (**PUE**) as a function of server utilization. That choice quietly penalizes the very server-consolidation decision the optimizer is supposed to reward.

This project builds a **reproducible, fully-cited, multi-objective optimization framework** that:

- Solves a **two-stage rolling-horizon Linear Program** (CVXPY + HiGHS) over **8,760 hourly time steps** (a full calendar year)
- Jointly schedules **server consolidation**, **workload deferral**, **UPS battery arbitrage**, and **solar self-consumption**
- Is calibrated end-to-end against **five named public datasets** (no unverifiable synthetic assumptions)
- **Identifies and fixes a real modeling defect** — the PUE–utilization inconsistency — that silently undermines a class of published data-center optimization models
- Adds an explicit **peak-demand guard constraint** so battery arbitrage can't create a new demand-charge peak
- Validates every reported saving with **paired t-tests** and physical-consistency correlation checks

> 📄 The full academic write-up — literature review, mathematical formulation, and discussion — lives in [`docs/`](docs/) and is summarized in [Methodology](#methodology) below.

---

## Key Results

Evaluated over the full 8,760-hour year against a realistic business-as-usual baseline (all servers on, no deferral, no arbitrage, no solar coordination):

| KPI | Baseline | Optimized | Improvement |
|---|---:|---:|---:|
| Total Energy Consumption | 10,245,030 kWh | 7,371,356 kWh | **▼ 28.0%** |
| Operating Cost | \$643,413 | \$418,720 | **▼ 34.9%** |
| Carbon Emissions | 1,872.8 t CO₂ | 1,217.9 t CO₂ | **▼ 35.0%** |
| Peak Grid Demand | 1,573 kW | 1,446 kW | **▼ 8.1%** |
| Renewable Utilization | 0.0% | 9.4% | **▲ 9.4 pp** |
| Server Consolidation | 0.0% | 39.9% | **▲ 39.9 pp** |
| Average PUE | 1.4107 | 1.4107 | statistically equal (falsification check ✅) |

All savings are statistically significant (paired t-test, **p < 0.001** across all 8,760 matched hourly observations — see [`results/kpi_summary_table.csv`](results/kpi_summary_table.csv)). The unchanged PUE confirms the savings are genuine scheduling gains, **not** an artifact of the cooling model rewarding fewer active servers.

<div align="center">
<img src="results/figures/08_kpi_summary.png" width="620" alt="Headline KPI summary chart">
</div>

<details>
<summary><b>See all result charts</b> (IT power, cost, carbon, UPS state-of-charge, solar vs. grid, consolidation, PUE)</summary>
<br>

| | |
|---|---|
| ![IT Power](results/figures/01_it_power.png) | ![Operating Cost](results/figures/02_operating_cost.png) |
| ![Carbon Emissions](results/figures/03_carbon_emissions.png) | ![UPS State of Charge](results/figures/04_ups_soc.png) |
| ![Solar vs Grid](results/figures/05_solar_vs_grid.png) | ![Server Consolidation](results/figures/06_server_consolidation.png) |
| ![PUE vs Temperature](results/figures/07_pue_vs_temperature.png) | |

</details>

---

## Methodology

```
┌──────────────────────┐     ┌───────────────────────┐     ┌───────────────────────┐     ┌──────────────────────┐
│  01. Dataset Builder  │ ──▶ │  02. Optimization Loop │ ──▶ │  03. KPI & Validation │ ──▶ │  04. Chart Generator │
│  8,760 hourly rows    │     │  Two-stage rolling LP   │     │  t-tests, r-values     │     │  8 result figures     │
│  5 public data sources│     │  (CVXPY + HiGHS solver) │     │  baseline vs. optimized│     │  navy/grey, 7-day MA  │
└──────────────────────┘     └───────────────────────┘     └───────────────────────┘     └──────────────────────┘
```

**Two-stage decomposition, per hour t:**
1. **Stage 1 (analytical):** the active server count `N(t)` is fixed by packing hourly demand onto the minimum servers needed at a target utilization — this removes the bilinear `N(t) × u(t)` term (Urgaonkar et al., 2011) that would otherwise make the problem non-convex.
2. **Stage 2 (LP):** with `N(t)` fixed, a small linear program solves the remaining continuous decisions — mean utilization, workload deferral, and (rule-informed) UPS charge/discharge — subject to battery state-of-charge, peak-demand-guard, and deferral-window constraints.

**Core equations** (full derivations and citations in the [report](#full-report)):

| Eq. | Relationship | Basis |
|---|---|---|
| IT power | `P_IT(t) = N(t) · [P_idle + (P_max − P_idle)·u(t)]` | Fan, Weber & Barroso (2007) |
| Cooling power | `P_cool(t) = α·P_IT(t) + β·P_IT(t)·max(T_out(t) − T_ref, 0)` | Pakbaznia & Pedram (2009) — corrected, absolute-power form |
| Facility power / PUE | `P_DC(t) = P_IT(t)(1+overhead) + P_cool(t)`,  `PUE(t) = P_DC(t)/P_IT(t)` | ASHRAE TC 9.9 (2021) |
| Battery SOC | `SOC(t) = SOC(t−1) + η_ch·Pc(t) − Pd(t)/η_dis` | IEEE Std 446-1995 |
| Objective | `min Σ_t [ w1·C(t)/C_ref + w2·CO2(t)/CO2_ref − w3·S_used(t)/Sol_ref ]` | Ghamkhari & Mohsenian-Rad (2013) |

**The PUE-consolidation fix, in one sentence:** if PUE is regressed directly against server *utilization*, then consolidating workload onto fewer, busier servers — which is exactly what the optimizer should do — makes utilization go up and therefore (spuriously) makes PUE look worse. Grounding PUE in **absolute IT power and outdoor temperature** instead (per Pakbaznia & Pedram) removes this feedback loop entirely — verified here by an unchanged average PUE (1.4107 → 1.4107) despite 39.9% server consolidation.

### Data sources (all named, all public)

| Source | Provides |
|---|---|
| [Alibaba Cluster Trace 2018](https://github.com/alibaba/clusterdata) | CPU demand shape |
| [NOAA ISD-Lite](https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database) | Outdoor temperature |
| [NREL NSRDB / PVWatts v8](https://nsrdb.nrel.gov/) | Solar generation |
| [CAISO OASIS 2022](http://oasis.caiso.com/) | Locational Marginal Price + demand-response events |
| [EPA eGRID2022](https://www.epa.gov/egrid) | Grid carbon-intensity factors |

---

## Quickstart

```bash
git clone https://github.com/<your-username>/data-center-energy-optimization.git
cd data-center-energy-optimization
pip install -r requirements.txt

# Run the full pipeline (≈2.5 minutes end-to-end)
python src/01_generate_dataset.py       # builds data/processed/datacenter_input_2022.csv
python src/02_optimization_model.py     # solves 8,760 hourly LPs → datacenter_optimized_2022.csv
python src/03_analysis_and_kpis.py      # KPI table + statistical validation
python src/04_generate_charts.py        # regenerates results/figures/*.png
```

Or run it in one click on Google Colab using `src/00_colab_runner.py` (installs dependencies and executes all four stages in sequence).

**Runtime:** ~132 seconds for all 8,760 LP solves, 0 solver fallbacks, on a standard Colab CPU runtime.

---

## Repository Structure

```
data-center-energy-optimization/
├── src/
│   ├── 00_colab_runner.py        # one-click orchestrator (Colab)
│   ├── 01_generate_dataset.py    # builds the 8,760-hour calibrated input dataset
│   ├── 02_optimization_model.py  # two-stage rolling-horizon LP (CVXPY + HiGHS)
│   ├── 03_analysis_and_kpis.py   # KPI computation + statistical validation
│   └── 04_generate_charts.py     # generates the 8 result figures
├── data/processed/
│   ├── datacenter_input_2022.csv     # 8,760 × 25 input dataset
│   └── datacenter_optimized_2022.csv # 8,760 × ~42 optimized schedule
├── results/
│   ├── kpi_summary_table.csv
│   └── figures/                  # 01_it_power.png … 08_kpi_summary.png
├── docs/
│   ├── Data_Center_Optimization_Report.pdf
│   └── Data_Center_Optimization_Defence_Report.docx
├── requirements.txt
├── CITATION.cff
├── LICENSE
└── README.md
```

## Full Report

The complete academic report — background, literature review (18 references), full mathematical formulation, data provenance/cross-validation, limitations, and future work — is in [`docs/Data_Center_Optimization_Report.pdf`](docs/Data_Center_Optimization_Report.pdf).

## Limitations & Future Work

This is a research prototype, not a production system — key open items (detailed in the report):
- UPS scheduling uses literature-backed deterministic price-threshold rules rather than a jointly-optimized stochastic MPC
- No grid export / feed-in tariff modeled (pure-consumer assumption)
- Single grid region (CAISO NP15) and single historical year (2022)
- Static objective weights → one point on the cost–carbon–renewable Pareto frontier, not the full curve

Planned extensions: rolling stochastic MPC for battery dispatch, McCormick-relaxation tightening of the two-stage decomposition, multi-facility geographic load balancing, and a live-feed real-time decision-support service.

## Citation

If this framework is useful in your own work, please cite it — see [`CITATION.cff`](CITATION.cff):

```bibtex
@software{rathod2026dcenergy,
  author  = {Rathod, Jay},
  title   = {Data Center Energy Management Optimization Framework},
  year    = {2026},
  url     = {https://github.com/<your-username>/data-center-energy-optimization},
  license = {MIT}
}
```

## Acknowledgements

Developed under the guidance of **Prof. Biswajit Mahanty**, Department of Industrial and Systems Engineering, **IIT Kharagpur**.

## License

Released under the [MIT License](LICENSE).
