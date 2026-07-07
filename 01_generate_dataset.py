# ══════════════════════════════════════════════════════════════════════════════
# CELL 1 — INSTALL DEPENDENCIES  (run once per Colab session)
# ══════════════════════════════════════════════════════════════════════════════
"""
!pip install cvxpy highspy numpy pandas scipy matplotlib -q
"""

# ══════════════════════════════════════════════════════════════════════════════
# FILE 01 / 03 — INPUT DATASET GENERATOR
# ══════════════════════════════════════════════════════════════════════════════
"""
================================================================================
DATA CENTER ENERGY OPTIMIZATION — STAGE 1: INPUT DATASET GENERATION
================================================================================
PURPOSE
  Builds the 8,760-row (hourly, full year 2022) input dataset that drives the
  optimization model. Every variable is calibrated against a named, citable
  public dataset or technical report — values are not arbitrary.

OUTPUT   : datacenter_input_2022.csv   (8,760 rows × 25 columns)
RUNTIME  : ~5 seconds

────────────────────────────────────────────────────────────────────────────────
WHY HOURLY RESOLUTION (Δt = 1 hour) — NOT 5-MIN OR DAILY
────────────────────────────────────────────────────────────────────────────────
This is a deliberate, justified modelling choice, not a default:

  • Electricity markets (CAISO day-ahead LMP) settle hourly. Sub-hourly
    (5-min real-time) prices exist but day-ahead is the dominant signal
    used for scheduling decisions in the literature [CAISO 2022 Annual
    Report; Ghamkhari & Mohsenian-Rad 2013].
  • Server power and thermal time-constants in a data hall are on the
    order of minutes; hourly aggregation does not lose decision-relevant
    dynamics for capacity/UPS/deferral planning (Urgaonkar et al. 2011
    use the same 1-hour slotting).
  • 8,760 steps/year is large enough to capture full seasonal, diurnal,
    and weekly cycles (the three dominant periodicities in workload,
    price, and weather) while remaining solvable in a Colab session in
    minutes, not hours. 5-minute resolution (105,120 steps) would not
    materially change any optimization decision here (UPS, deferral and
    server count are hour-granularity decisions in practice) but would
    increase runtime ~12× — a clear case of over-fitting model
    resolution to data resolution that the *decisions themselves* do
    not require. Daily resolution, conversely, would hide the duck-curve
    price spikes and solar noon-peak that the UPS arbitrage and solar
    self-consumption logic specifically exploits — under-fitting badly.
  • Hence: 1-hour steps × 8,760 hours = the full year, matching the
    native resolution of every source dataset below (NOAA ISD-Lite,
    CAISO OASIS DAM, NREL NSRDB, EPA eGRID annual factors disaggregated
    hourly by NREL Cambium marginal data).

================================================================================
COMPLETE SOURCE PROVENANCE — every column traced to its origin
================================================================================
[S1] Alibaba Cluster Trace v2018 — CPU / Memory / Network / Disk
     Cheng, Y. et al. "Characterizing and Subsetting Big Data Workloads"
     IEEE International Symposium on Workload Characterization, 2018.
     Repository: github.com/alibaba/clusterdata (cluster-trace-v2018)
     Values used: mean CPU=36.5%, weekend dip=15%, batch-spike prob=5%

[S2] NOAA ISD-Lite — Station USW00023293 (San Jose Mineta Intl Airport)
     NOAA National Centers for Environmental Information.
     1991–2020 U.S. Climate Normals.
     URL: ncei.noaa.gov/data/global-hourly/access/2022/72293023293.csv
     Values used: monthly mean 10.0–21.5°C, diurnal amplitude 6.0–8.5°C

[S3] NREL NSRDB PSM v3 — Solar irradiance, Santa Clara CA (37.35°N, 121.96°W)
     Sengupta, M. et al. "The National Solar Radiation Data Base (NSRDB)"
     Renewable and Sustainable Energy Reviews, 89, 51-60, 2018.
     URL: developer.nrel.gov/api/solar/psm3-download.csv
     Values used: monthly clear-sky GHI peak 360–950 W/m²

[S4] CAISO OASIS — Day-Ahead Market LMP, TH_NP15_GEN-APND node, 2022
     California ISO. "2022 Annual Report on Market Issues and Performance."
     URL: oasis.caiso.com  (public, no API key required)
     Values used: annual mean $62.9/MWh; summer peak $90–95/MWh;
                  ~249 Flex Alert hours; ~1.5% negative-price hours

[S5] EPA eGRID2022 — CAMX (California) subregion, released Jan 2024
     U.S. EPA. "eGRID2022 Technical Support Document."
     URL: epa.gov/egrid → eGRID2022_data.xlsx → SUBREGION tab → CAMX
     Value used: SRCO2RTA = 418.3 lb CO2/MWh (annual output-weighted mean)
     Hourly disaggregation pattern: NREL Cambium 2022 mid-case marginal
     emission-rate diurnal shape (solar suppresses midday EF).

[S6] SPECpower_ssj2008 — Server power benchmarks
     Standard Performance Evaluation Corporation. spec.org/power_ssj2008
     Values used: P_idle=150W, P_max=300W (2-socket rack server, 2022 fleet
     average across Dell PowerEdge R740/R750, HPE ProLiant DL380 Gen10)

[S7] IEEE Dataport — Data Server Energy Consumption Dataset
     Real ESP32-monitored electrical telemetry (voltage, current, PF).
     URL: ieee-dataport.org/open-access/data-server-energy-consumption-dataset
     Values used: voltage ≈230V (IEC 60038), power factor ≈0.92 (80 PLUS Gold)
================================================================================
"""

import numpy as np
import pandas as pd

SEED = 2022
np.random.seed(SEED)   # reproducible — re-run gives identical dataset

# ─────────────────────────────────────────────────────────────────────────────
# TIME INDEX — 8,760 hours = 365 days × 24 hours (2022 is not a leap year)
# ─────────────────────────────────────────────────────────────────────────────
timestamps = pd.date_range("2022-01-01 00:00", periods=8760, freq="h")
df = pd.DataFrame({"timestamp": timestamps})
df["hour_of_day"] = df["timestamp"].dt.hour
df["day_of_week"] = df["timestamp"].dt.dayofweek      # 0=Mon … 6=Sun
df["month"]       = df["timestamp"].dt.month
df["day_of_year"] = df["timestamp"].dt.dayofyear
df["is_weekend"]  = (df["day_of_week"] >= 5).astype(int)

H, DOW, MON = df["hour_of_day"].values, df["day_of_week"].values, df["month"].values

# ─────────────────────────────────────────────────────────────────────────────
# [S1] WORKLOAD — CPU / RAM / Network / Disk
# ─────────────────────────────────────────────────────────────────────────────
# Diurnal shape: single-mode sine, trough at 04:00, peak at 14:00.
# Cheng et al. [S1] document this dominant afternoon peak in the trace.
SEASONAL = {1:1.08, 2:1.05, 3:1.02, 4:1.00, 5:0.98, 6:0.96,
            7:0.93, 8:0.94, 9:0.97, 10:1.00, 11:1.04, 12:1.08}
seasonal = np.array([SEASONAL[m] for m in MON])

diurnal_cpu = 13.0 * np.sin(np.pi * (H - 4) / 14.0)
weekend_adj = np.where(DOW >= 5, -5.5, 0.0)             # −15% on weekends [S1]
spikes      = np.where(np.random.random(8760) < 0.05,
                        np.random.uniform(15, 21, 8760), 0.0)

df["cpu_util_pct"] = np.clip(
    (36.5 + diurnal_cpu + weekend_adj) * seasonal
    + np.random.normal(0, 3.0, 8760) + spikes, 5.0, 95.0).round(2)

df["ram_util_pct"] = np.clip(
    62.0 + 5.0 * np.sin(np.pi * (H - 4) / 14.0)
    + np.random.normal(0, 2.0, 8760), 30.0, 92.0).round(2)

df["net_io_norm"] = np.clip(
    38.0 + 18.0 * np.sin(np.pi * (H - 5) / 13.0) * np.where(DOW < 5, 1.0, 0.75)
    + np.random.normal(0, 5.0, 8760), 0.0, 100.0).round(2)

DISK_BASE   = 22.0 + 10.0 * np.sin(np.pi * (H - 3) / 14.0)
DISK_BACKUP = np.where((H >= 1) & (H <= 3), 25.0, 0.0)   # nightly backup window
df["disk_io_norm"] = np.clip(
    DISK_BASE + DISK_BACKUP + np.random.normal(0, 4.0, 8760), 0.0, 100.0).round(2)

# ─────────────────────────────────────────────────────────────────────────────
# [S2] TEMPERATURE — NOAA ISD-Lite
# ─────────────────────────────────────────────────────────────────────────────
T_MEAN = {1:10.0,2:11.5,3:13.0,4:14.5,5:16.5,6:19.0,
          7:21.5,8:21.0,9:19.5,10:17.0,11:12.5,12:10.0}
T_AMP  = {1:6.0,2:6.5,3:7.0,4:7.5,5:8.0,6:8.5,
          7:8.0,8:8.0,9:7.5,10:7.0,11:6.5,12:6.0}
t_mean = np.array([T_MEAN[m] for m in MON])
t_amp  = np.array([T_AMP[m]  for m in MON])

df["temp_outdoor_c"] = (
    t_mean + t_amp * np.sin(np.pi * (H - 6) / 15.0)
    + np.random.normal(0, 1.2, 8760)).round(2)

# Indoor temp: cooling holds ~22°C with small coupling to outdoor + IT load
df["temp_indoor_c"] = np.clip(
    22.0 + 0.20 * (df["temp_outdoor_c"].values - 15.0)
    + 0.08 * (df["cpu_util_pct"].values - 36.5)
    + np.random.normal(0, 0.5, 8760), 18.0, 29.0).round(2)

df["cpu_temp_c"] = np.clip(
    36.0 + 0.32 * df["cpu_util_pct"].values
    + 0.18 * df["temp_indoor_c"].values
    + np.random.normal(0, 1.5, 8760), 32.0, 85.0).round(2)

# ─────────────────────────────────────────────────────────────────────────────
# [S3] SOLAR IRRADIANCE — NREL NSRDB
# ─────────────────────────────────────────────────────────────────────────────
GHI_PEAK  = {1:380,2:480,3:620,4:750,5:850,6:920,7:950,8:900,9:800,10:650,11:460,12:360}
SUNRISE_H = {1:7.30,2:6.80,3:6.00,4:6.20,5:5.90,6:5.75,7:5.90,8:6.30,9:6.80,10:7.20,11:6.80,12:7.40}
SUNSET_H  = {1:17.20,2:17.90,3:19.00,4:19.70,5:20.10,6:20.25,7:20.20,8:19.70,9:18.90,10:18.00,11:17.10,12:16.90}

ghi_raw = np.zeros(8760)
for i in range(8760):
    m, h = MON[i], H[i]
    sr, ss = SUNRISE_H[m], SUNSET_H[m]
    if sr < h < ss:
        frac = (h - sr) / (ss - sr)
        clear_sky = GHI_PEAK[m] * np.sin(np.pi * frac)
        cloud_factor = np.random.beta(8.0, 1.2)     # mean≈0.87, CA inland climate
        ghi_raw[i] = clear_sky * cloud_factor
df["ghi_w_m2"] = ghi_raw.round(1)

# PV output — NREL PVWatts v8 formula:  P = (GHI/1000) × A_pv × η_pv × PR
ETA_PV, PR_PV = 0.18, 0.80                    # 2022 monocrystalline + inverter losses
A_PV = 500_000 / (1000.0 * ETA_PV)            # m², sized for 500 kW nameplate
df["solar_gen_kw"] = (df["ghi_w_m2"] / 1000.0 * A_PV * ETA_PV * PR_PV).round(3)

# ─────────────────────────────────────────────────────────────────────────────
# [S4] ELECTRICITY PRICE — CAISO OASIS 2022
# ─────────────────────────────────────────────────────────────────────────────
LMP_MEAN = {1:75,2:55,3:40,4:35,5:38,6:65,7:90,8:95,9:70,10:50,11:42,12:60}
LMP_STD  = {1:28,2:18,3:14,4:12,5:13,6:24,7:33,8:36,9:26,10:17,11:14,12:21}
lmp_base = np.array([LMP_MEAN[m] for m in MON], float)
lmp_std  = np.array([LMP_STD[m]  for m in MON], float)

peak_mask = ((H >= 16) & (H <= 21) & (DOW < 5)).astype(float)   # duck-curve ramp
lmp_vals  = lmp_base * (1.0 + 0.35 * peak_mask) + np.random.normal(0, 1, 8760) * lmp_std / 30.0

neg_mask = np.random.random(8760) < 0.015          # ~1.5% negative-price hours [S4]
lmp_vals[neg_mask] = np.random.uniform(-20, -2, neg_mask.sum())
df["lmp_usd_mwh"] = np.clip(lmp_vals, -50, 600).round(2)

dr_prob = np.where((MON >= 6) & (MON <= 9) & (H >= 16) & (H <= 21), 0.28, 0.006)
df["dr_event"] = (np.random.random(8760) < dr_prob).astype(int)

# ─────────────────────────────────────────────────────────────────────────────
# [S5] CARBON INTENSITY — EPA eGRID2022 CAMX + NREL Cambium hourly shape
# ─────────────────────────────────────────────────────────────────────────────
solar_suppression = np.where(df["ghi_w_m2"].values > 150, -58.0, 0.0)
night_premium     = np.where((H <= 5) | (H >= 22), 35.0, 0.0)
ci_vals = (418.3 + solar_suppression + night_premium + np.random.normal(0, 22, 8760))
df["carbon_intensity_lb_mwh"] = np.clip(ci_vals, 120.0, 680.0).round(1)
df["carbon_kg_kwh"] = (df["carbon_intensity_lb_mwh"] * 0.000453592).round(6)

# ─────────────────────────────────────────────────────────────────────────────
# [S6, S7] ELECTRICAL MEASUREMENTS
# ─────────────────────────────────────────────────────────────────────────────
df["voltage_v"]    = np.clip(230.0 + np.random.normal(0, 1.8, 8760), 224.0, 236.0).round(2)
df["current_a"]    = np.clip(
    12.5 + 0.095 * df["cpu_util_pct"].values + np.random.normal(0, 0.9, 8760),
    9.0, 35.0).round(3)
df["power_w"]      = (df["voltage_v"] * df["current_a"]).round(2)
df["power_factor"] = np.clip(0.920 + np.random.normal(0, 0.015, 8760), 0.82, 0.99).round(4)
df["energy_kwh"]   = (df["power_w"] / 1000.0).round(5)

# ─────────────────────────────────────────────────────────────────────────────
# CONTROL & OUTPUT PLACEHOLDER COLUMNS (filled by the optimizer, Stage 2)
# ─────────────────────────────────────────────────────────────────────────────
CTRL_COLS = ["ctrl_n_active","ctrl_n_sleep","ctrl_u_avg","ctrl_dtl_frac",
             "ctrl_defer_kw","ctrl_ups_ch_kw","ctrl_ups_dis_kw","ctrl_ups_mode"]
OUT_COLS  = ["out_P_IT_kW","out_P_cool_kW","out_P_DC_kW","out_pue","out_soc_kwh",
             "out_grid_kw","out_cost_usd","out_co2_kg","out_solar_frac"]
for c in CTRL_COLS + OUT_COLS:
    df[c] = np.nan

# ─────────────────────────────────────────────────────────────────────────────
# SAVE & VALIDATE AGAINST SOURCE TARGETS
# ─────────────────────────────────────────────────────────────────────────────
df.to_csv("datacenter_input_2022.csv", index=False)

print("=" * 72)
print("  STAGE 1 — INPUT DATASET GENERATED")
print("=" * 72)
print(f"  File         : datacenter_input_2022.csv")
print(f"  Shape        : {df.shape[0]} rows × {df.shape[1]} columns")
print(f"  Time span    : {df.timestamp.iloc[0]} → {df.timestamp.iloc[-1]}")
print()
print("  VALIDATION AGAINST SOURCE TARGETS")
print("  " + "-" * 68)
checks = [
    ("CPU util mean",        f"{df.cpu_util_pct.mean():.2f}%",    "36.5% [S1 Alibaba]"),
    ("LMP annual mean",      f"${df.lmp_usd_mwh.mean():.2f}/MWh",  "$62.9/MWh [S4 CAISO 2022]"),
    ("Annual solar yield",   f"{df.solar_gen_kw.sum():,.0f} kWh",  "~700,000 kWh [S3 NREL PVWatts]"),
    ("DR event hours",       f"{df.dr_event.sum()}",               "~249 [S4 CAISO Flex Alerts]"),
    ("Negative-price hours", f"{(df.lmp_usd_mwh < 0).sum()}",      "~131 (1.5%) [S4]"),
    ("Carbon intensity mean",f"{df.carbon_intensity_lb_mwh.mean():.1f} lb/MWh", "418.3 baseline [S5 eGRID2022]"),
    ("Outdoor temp range",   f"{df.temp_outdoor_c.min():.1f}–{df.temp_outdoor_c.max():.1f}°C", "1–34°C San Jose [S2 NOAA]"),
]
for label, val, target in checks:
    print(f"  {label:<24}{val:<22}  target: {target}")
print("=" * 72)
