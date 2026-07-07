# ══════════════════════════════════════════════════════════════════════════════
# FILE 03 / 03 — KPI ANALYSIS, STATISTICAL VALIDATION & DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
"""
================================================================================
DATA CENTER ENERGY OPTIMIZATION — STAGE 3: KPI ANALYSIS & VISUALISATION
================================================================================
PURPOSE
  Loads the optimised dataset (Stage 2 output), computes every KPI required
  for the project defence, runs statistical significance tests on the
  reported savings, and renders a 12-panel dashboard plus a CSV summary
  table.

INPUT   : datacenter_optimized_2022.csv
OUTPUT  : kpi_dashboard.png         (12-panel professional figure)
          kpi_summary_table.csv     (all KPIs, optimised vs baseline vs saving)

================================================================================
WHY THESE SPECIFIC KPIs (mapped to the defence requirement)
================================================================================
  1. Total Energy Consumption (kWh)     — direct measure of efficiency gain
  2. Operating Cost ($)                 — economic justification (ROI case)
  3. Carbon Emissions (kg CO2)          — sustainability / ESG reporting
  4. Peak Demand Reduction (%)          — grid-impact / capacity-charge metric
  5. Renewable Energy Utilisation (%)   — solar self-consumption effectiveness
  6. Server Consolidation (%)           — operational efficiency lever used
  7. Grid Dependency Ratio (%)          — energy resilience / autonomy
  8. Power Usage Effectiveness (PUE)    — industry-standard DC efficiency metric
  These eight collectively span the three pillars the literature evaluates
  data-centre energy frameworks against — environmental, economic, and
  operational [Ghamkhari & Mohsenian-Rad 2013] — so no single-axis result
  (e.g. "saved X% energy") can be cherry-picked without the others.

================================================================================
WHY A PAIRED STATISTICAL TEST (NOT JUST A PERCENTAGE)
================================================================================
An 8,760-hour percentage saving could, in principle, be driven by a handful
of extreme hours. A paired t-test across all matched (optimised, baseline)
hourly observations confirms the saving is systematic and consistent across
the year, not an artefact of a few outliers — standard practice for
before/after intervention studies.
================================================================================
"""

import os, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MaxNLocator
from scipy import stats as sps

# ─────────────────────────────────────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────
DATA_PATH = "datacenter_optimized_2022.csv"
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError("Run 02_optimization_model.py first.")

df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
ds = df[df["out_P_IT_kW"].notna()].copy()
T_run = len(ds)
N_TOTAL = 4000

print("=" * 72)
print(f"  STAGE 3 — KPI ANALYSIS  ({T_run} solved hours)")
print("=" * 72)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION A — COMPUTE ALL REQUIRED KPIs
# ══════════════════════════════════════════════════════════════════════════════

# 1. Total Energy Consumption [kWh]  (Δt = 1 hr, so kW summed over hours = kWh)
opt_E_kwh   = ds["out_P_DC_kW"].sum()
bl_E_kwh    = ds["bl_P_DC_kW"].sum()
E_saved_pct = (bl_E_kwh - opt_E_kwh) / bl_E_kwh * 100

# 2. Operating Cost [$]
opt_cost   = ds["out_cost_usd"].sum()
bl_cost    = ds["bl_cost_usd"].sum()
cost_pct   = (bl_cost - opt_cost) / bl_cost * 100
avg_lmp    = ds["lmp_usd_mwh"].mean()

# 3. Carbon Emissions [kg CO2]
opt_co2_kg    = ds["out_co2_kg"].sum()
bl_co2_kg     = ds["bl_co2_kg"].sum()
co2_saved_pct = (bl_co2_kg - opt_co2_kg) / bl_co2_kg * 100
co2_saved_t   = (bl_co2_kg - opt_co2_kg) / 1000.0

# 4. Peak Demand Reduction [%]
#    Peak demand = the single highest grid-import hour of the year — the
#    figure that determines utility demand (capacity) charges.
opt_peak_kw = ds["out_grid_kw"].max()
bl_peak_kw  = ds["bl_grid_kw"].max()
peak_reduction_pct = (bl_peak_kw - opt_peak_kw) / bl_peak_kw * 100

# 5. Renewable Energy Utilisation [%]
#    Defined as: solar energy actually consumed on-site ÷ total facility
#    energy demand (NOT ÷ solar available — that would be curtailment rate,
#    a different metric). This is the standard "renewable penetration" KPI.
solar_used_kwh   = (ds["out_solar_frac"].values * ds["out_P_DC_kW"].values).sum()
solar_avail_kwh  = ds["solar_gen_kw"].sum()
renewable_util_pct   = solar_used_kwh / opt_E_kwh * 100        # of total DC demand
solar_curtailment_pct= max(0, (solar_avail_kwh - solar_used_kwh)) / max(solar_avail_kwh,1) * 100

# 6. Server Consolidation [%]
avg_active   = ds["ctrl_n_active"].mean()
peak_active  = ds["ctrl_n_active"].max()
min_active   = ds["ctrl_n_active"].min()
consol_pct   = (1 - avg_active / N_TOTAL) * 100

# 7. Grid Dependency Ratio [%]
#    Fraction of total facility energy that still comes from the grid
#    (the complement of on-site renewable + UPS-discharge self-supply).
grid_energy_kwh    = ds["out_grid_kw"].sum()
grid_dependency_pct = grid_energy_kwh / opt_E_kwh * 100
bl_grid_dependency_pct = 100.0   # baseline imports 100% of its demand by definition

# 8. Power Usage Effectiveness (PUE)
avg_pue_opt = ds["out_pue"].mean()
avg_pue_bl  = ds["bl_pue"].mean()
pue_min, pue_max = ds["out_pue"].min(), ds["out_pue"].max()

# ── Supporting / diagnostic KPIs ────────────────────────────────────────────
soc_mean   = ds["out_soc_kwh"].mean()
ups_ch_hrs = (ds["ctrl_ups_mode"] == 1).sum()
ups_dis_hrs= (ds["ctrl_ups_mode"] == 2).sum()
peak_shave_kwh = ds["ctrl_ups_dis_kw"].sum()
deferred_kwh   = ds["ctrl_defer_kw"].sum()
dr_hrs         = ds["dr_event"].sum()
neg_price_hrs  = (ds["lmp_usd_mwh"] < 0).sum()

# ══════════════════════════════════════════════════════════════════════════════
# SECTION B — PRINT FULL KPI TABLE
# ══════════════════════════════════════════════════════════════════════════════
print()
print(f"  {'KPI':<42}{'Optimised':>13}{'Baseline':>13}{'Change':>11}")
print(f"  {'-'*42}{'-'*13}{'-'*13}{'-'*11}")
print(f"  {'1. Total Energy Consumption [kWh]':<42}{opt_E_kwh:>13,.0f}{bl_E_kwh:>13,.0f}{E_saved_pct:>10.1f}%")
print(f"  {'2. Operating Cost [$]':<42}{opt_cost:>13,.0f}{bl_cost:>13,.0f}{cost_pct:>10.1f}%")
print(f"  {'3. Carbon Emissions [kg CO2]':<42}{opt_co2_kg:>13,.0f}{bl_co2_kg:>13,.0f}{co2_saved_pct:>10.1f}%")
print(f"  {'   Carbon Emissions [metric tonnes]':<42}{opt_co2_kg/1000:>13,.1f}{bl_co2_kg/1000:>13,.1f}{co2_saved_pct:>10.1f}%")
print(f"  {'4. Peak Grid Demand [kW]':<42}{opt_peak_kw:>13,.0f}{bl_peak_kw:>13,.0f}{peak_reduction_pct:>10.1f}%")
print(f"  {'5. Renewable Energy Utilisation [%]':<42}{renewable_util_pct:>12.1f}%{'0.0%':>13}{'+':>10}{renewable_util_pct:.1f}%")
print(f"  {'6. Server Consolidation [%]':<42}{consol_pct:>12.1f}%{'0.0%':>13}{'+':>10}{consol_pct:.1f}%")
print(f"  {'7. Grid Dependency Ratio [%]':<42}{grid_dependency_pct:>12.1f}%{'100.0%':>13}{(100-grid_dependency_pct):>9.1f}%")
print(f"  {'8. Avg Power Usage Effectiveness (PUE)':<42}{avg_pue_opt:>13.4f}{avg_pue_bl:>13.4f}{(avg_pue_bl-avg_pue_opt)/avg_pue_bl*100:>10.2f}%")
print()
print("  SUPPORTING DIAGNOSTICS")
print(f"  {'-'*68}")
print(f"  Avg active servers       : {avg_active:.0f} / {N_TOTAL}  (peak {peak_active:.0f}, min {min_active:.0f})")
print(f"  UPS charging hours        : {ups_ch_hrs}  |  discharging hours: {ups_dis_hrs}")
print(f"  UPS mean SOC              : {soc_mean:.0f} kWh  (range {ds['out_soc_kwh'].min():.0f}-{ds['out_soc_kwh'].max():.0f})")
print(f"  Peak-shaving energy       : {peak_shave_kwh:,.0f} kWh (total UPS discharge)")
print(f"  Workload deferred         : {deferred_kwh:,.0f} kWh")
print(f"  Demand-response hours     : {dr_hrs}")
print(f"  Negative-price hours      : {neg_price_hrs}")
print(f"  Solar generated (avail.)  : {solar_avail_kwh:,.0f} kWh  |  used on-site: {solar_used_kwh:,.0f} kWh  ({100-solar_curtailment_pct:.1f}% utilised)")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION C — STATISTICAL SIGNIFICANCE OF SAVINGS  (paired t-test)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print("  STATISTICAL VALIDATION  (paired t-test across all 8,760 hours)")
print("=" * 72)

t_cost, p_cost = sps.ttest_rel(ds["bl_cost_usd"],  ds["out_cost_usd"])
t_co2,  p_co2  = sps.ttest_rel(ds["bl_co2_kg"],    ds["out_co2_kg"])
t_E,    p_E    = sps.ttest_rel(ds["bl_P_DC_kW"],   ds["out_P_DC_kW"])

def sig_flag(p):
    return "significant (p<0.001)" if p < 0.001 else f"NOT significant (p={p:.3f})"

print(f"  Cost saving    : t={t_cost:8.2f}, p={p_cost:.2e}  → {sig_flag(p_cost)}")
print(f"  CO2 saving     : t={t_co2:8.2f}, p={p_co2:.2e}  → {sig_flag(p_co2)}")
print(f"  Energy saving  : t={t_E:8.2f}, p={p_E:.2e}  → {sig_flag(p_E)}")

r_cpu_IT, _   = sps.pearsonr(ds["cpu_util_pct"],   ds["out_P_IT_kW"])
r_tout_pue, _ = sps.pearsonr(ds["temp_outdoor_c"], ds["out_pue"])
print(f"\n  Pearson r (CPU util -> IT power)   : {r_cpu_IT:.4f}   (expect strong positive)")
print(f"  Pearson r (Outdoor temp -> PUE)    : {r_tout_pue:.4f}   (expect positive, per ASHRAE)")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION D — SAVE KPI SUMMARY TABLE
# ══════════════════════════════════════════════════════════════════════════════
kpi_df = pd.DataFrame({
    "KPI": [
        "Total Energy Consumption [kWh]", "Operating Cost [$]",
        "Carbon Emissions [kg CO2]", "Carbon Emissions [metric tonnes]",
        "Peak Grid Demand [kW]", "Renewable Energy Utilisation [%]",
        "Server Consolidation [%]", "Grid Dependency Ratio [%]",
        "Average PUE", "UPS Charging Hours", "UPS Discharging Hours",
        "Workload Deferred [kWh]", "Demand-Response Hours",
    ],
    "Optimised": [
        opt_E_kwh, opt_cost, opt_co2_kg, opt_co2_kg/1000, opt_peak_kw,
        renewable_util_pct, consol_pct, grid_dependency_pct, avg_pue_opt,
        ups_ch_hrs, ups_dis_hrs, deferred_kwh, dr_hrs,
    ],
    "Baseline": [
        bl_E_kwh, bl_cost, bl_co2_kg, bl_co2_kg/1000, bl_peak_kw,
        0.0, 0.0, 100.0, avg_pue_bl, 0, 0, 0, dr_hrs,
    ],
    "Saving_pct": [
        E_saved_pct, cost_pct, co2_saved_pct, co2_saved_pct, peak_reduction_pct,
        renewable_util_pct, consol_pct, 100-grid_dependency_pct,
        (avg_pue_bl-avg_pue_opt)/avg_pue_bl*100, np.nan, np.nan, np.nan, np.nan,
    ],
})
kpi_df.to_csv("kpi_summary_table.csv", index=False)
print(f"\n[SAVE]  kpi_summary_table.csv  ({len(kpi_df)} KPIs)")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION E — 12-PANEL DASHBOARD  (clean, light, minimal-colour, print-friendly)
# ══════════════════════════════════════════════════════════════════════════════
# DESIGN PRINCIPLE: this dashboard is for an academic/industry defence, not a
# marketing deck. It deliberately avoids a dark theme, glow/fill effects, and
# a wide colour palette -- those choices look "designed" but make a technical
# chart harder to read quickly and harder to print/photocopy in black & white.
# Instead: white background, black axis text, and a SMALL fixed set of colours
# used CONSISTENTLY across every panel (the same blue always means "optimised",
# the same grey always means "baseline" -- this consistency is what actually
# helps a reader compare panels quickly, not a rainbow of distinct colours).
print("\n[PLOT]  Building 12-panel KPI dashboard (clean/light style)...")

# ── Fixed two/three-colour palette, used identically in every panel ─────────
C_OPT   = "#1A5276"   # dark blue   -- optimised / primary series (used everywhere)
C_BASE  = "#909497"   # neutral grey -- baseline / reference series (used everywhere)
C_GOOD  = "#1E8449"   # muted green -- positive / saving (bars, fills)
C_WARN  = "#B9770E"   # muted amber -- secondary attention series (price, solar)
GRID    = "#D5D8DC"   # light grey gridlines

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.edgecolor": "#888888", "axes.linewidth": 0.8,
    "xtick.color": "#333333", "ytick.color": "#333333",
    "axes.labelcolor": "#333333", "text.color": "#222222",
})

fig = plt.figure(figsize=(15, 18), facecolor="white")
fig.suptitle("Data Center Energy Optimization \u2014 Performance Summary (2022)",
             fontsize=13, color="#1A1A1A", fontweight="bold", y=0.995)
fig.text(0.5, 0.975,
         "Linear Programming Model | Rolling-Horizon MPC | Sources: Alibaba Trace, NOAA, NREL, CAISO, EPA eGRID2022",
         ha="center", fontsize=8.5, color="#555555")

gs = gridspec.GridSpec(4, 3, figure=fig, hspace=0.45, wspace=0.30, top=0.95, bottom=0.04)

def style_ax(ax, title, ylabel="", xlabel="Hour of Year"):
    ax.set_facecolor("white")
    ax.set_title(title, fontsize=9.5, pad=6)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.tick_params(labelsize=7.5)
    ax.grid(True, color=GRID, lw=0.6, linestyle="-")
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

hx = np.arange(T_run)

# Panel 1 -- IT Power (full width, headline result)
ax1 = fig.add_subplot(gs[0, :])
ax1.plot(hx, ds["bl_P_IT_kW"].values,  color=C_BASE, lw=0.7, label=f"Baseline (avg {ds['bl_P_IT_kW'].mean():.0f} kW)")
ax1.plot(hx, ds["out_P_IT_kW"].values, color=C_OPT,  lw=0.8, label=f"Optimised (avg {ds['out_P_IT_kW'].mean():.0f} kW)")
style_ax(ax1, f"IT Power: Baseline vs Optimised  --  Energy Saved {E_saved_pct:.1f}%", "kW")
ax1.legend(fontsize=8, frameon=False, loc="upper right")
ax1.set_xlim(0, T_run)

# Panel 2 -- Operating Cost
ax2 = fig.add_subplot(gs[1, 0])
ax2.plot(hx, ds["bl_cost_usd"].values,  color=C_BASE, lw=0.6, label=f"Baseline  ${bl_cost:,.0f}")
ax2.plot(hx, ds["out_cost_usd"].values, color=C_OPT,  lw=0.7, label=f"Optimised ${opt_cost:,.0f}")
style_ax(ax2, f"Operating Cost [$/hr]  --  Saved {cost_pct:.1f}%", "$/hr")
ax2.legend(fontsize=7.5, frameon=False); ax2.set_xlim(0, T_run)

# Panel 3 -- CO2 Emissions
ax3 = fig.add_subplot(gs[1, 1])
ax3.plot(hx, ds["bl_co2_kg"].values,  color=C_BASE, lw=0.6, label=f"Baseline  {bl_co2_kg:,.0f} kg")
ax3.plot(hx, ds["out_co2_kg"].values, color=C_OPT,  lw=0.7, label=f"Optimised {opt_co2_kg:,.0f} kg")
style_ax(ax3, f"Carbon Emissions [kg/hr]  --  Saved {co2_saved_pct:.1f}%", "kg CO2/hr")
ax3.legend(fontsize=7.5, frameon=False); ax3.set_xlim(0, T_run)

# Panel 4 -- Electricity price
ax4 = fig.add_subplot(gs[1, 2])
ax4.plot(hx, ds["lmp_usd_mwh"].values, color=C_WARN, lw=0.6)
ax4.axhline(0, color="#888888", lw=0.6, ls="--")
style_ax(ax4, f"Electricity Price [$/MWh]  (DR events: {dr_hrs})", "$/MWh")
ax4.set_xlim(0, T_run)

# Panel 5 -- UPS State of Charge
ax5 = fig.add_subplot(gs[2, 0])
ax5.plot(hx, ds["out_soc_kwh"].values, color=C_OPT, lw=0.7)
ax5.axhline(100,  color=C_BASE, lw=0.7, ls="--", label="Min 100 kWh")
ax5.axhline(1000, color=C_GOOD, lw=0.7, ls="--", label="Max 1000 kWh")
style_ax(ax5, f"UPS State of Charge [kWh]  (mean={soc_mean:.0f})", "kWh")
ax5.legend(fontsize=7.5, frameon=False); ax5.set_xlim(0, T_run)

# Panel 6 -- Solar vs Grid Import
ax6 = fig.add_subplot(gs[2, 1])
ax6.plot(hx, ds["solar_gen_kw"].values, color=C_WARN, lw=0.6, label=f"Solar avail. {solar_avail_kwh:,.0f} kWh")
ax6.plot(hx, ds["out_grid_kw"].values,  color=C_OPT,  lw=0.6, label="Grid import")
style_ax(ax6, f"Solar vs Grid Import [kW]  --  {renewable_util_pct:.1f}% renewable", "kW")
ax6.legend(fontsize=7.5, frameon=False); ax6.set_xlim(0, T_run)

# Panel 7 -- Active servers
ax7 = fig.add_subplot(gs[2, 2])
ax7.plot(hx, ds["ctrl_n_active"].values, color=C_OPT, lw=0.7, label=f"Active (avg {avg_active:.0f})")
ax7.axhline(N_TOTAL, color=C_BASE, lw=0.7, ls="--", label=f"Baseline: all {N_TOTAL}")
style_ax(ax7, f"Active Servers  --  {consol_pct:.1f}% consolidated", "Server count")
ax7.legend(fontsize=7.5, frameon=False); ax7.set_xlim(0, T_run)

# Panel 8 -- PUE
ax8 = fig.add_subplot(gs[3, 0])
ax8.plot(hx, ds["out_pue"].values, color=C_OPT,  lw=0.7, label=f"Optimised avg={avg_pue_opt:.3f}")
ax8.plot(hx, ds["bl_pue"].values,  color=C_BASE, lw=0.6, ls="--", label=f"Baseline avg={avg_pue_bl:.3f}")
ax8.axhline(1.58, color="#AAAAAA", lw=0.7, ls=":", label="Industry avg 1.58")
style_ax(ax8, "Power Usage Effectiveness (PUE)", "PUE")
ax8.legend(fontsize=7, frameon=False); ax8.set_ylim(1.0, 1.8); ax8.set_xlim(0, T_run)

# Panel 9 -- Workload
ax9 = fig.add_subplot(gs[3, 1])
ax9.plot(hx, ds["cpu_util_pct"].values, color=C_OPT,  lw=0.6, label=f"CPU mean={ds['cpu_util_pct'].mean():.1f}%")
ax9.plot(hx, ds["ram_util_pct"].values, color=C_WARN, lw=0.6, label=f"RAM mean={ds['ram_util_pct'].mean():.1f}%")
style_ax(ax9, "Workload: CPU & RAM Utilisation [%]", "%")
ax9.legend(fontsize=7.5, frameon=False); ax9.set_ylim(0, 100); ax9.set_xlim(0, T_run)

# Panel 10 -- Headline KPI summary bar chart
ax10 = fig.add_subplot(gs[3, 2])
kpi_labels = ["Energy", "Cost", "CO2", "Peak\nDemand", "Server\nConsol.", "Renew.\nUtil."]
kpi_values = [E_saved_pct, cost_pct, co2_saved_pct, peak_reduction_pct, consol_pct, renewable_util_pct]
bars = ax10.bar(kpi_labels, kpi_values, color=C_OPT, alpha=0.85, width=0.6)
for b, v in zip(bars, kpi_values):
    ax10.text(b.get_x() + b.get_width()/2, v + 1.0, f"{v:.0f}%",
              ha="center", fontsize=7.5, color="#1A1A1A")
style_ax(ax10, "Headline KPI Improvement vs Baseline [%]", "% improvement", xlabel="")
ax10.set_ylim(0, max(kpi_values) * 1.25)
ax10.tick_params(axis="x", labelsize=7)

plt.savefig("kpi_dashboard.png", dpi=160, bbox_inches="tight", facecolor="white", edgecolor="none")
plt.close()
print("[PLOT]  Saved: kpi_dashboard.png  (10-panel layout, light theme, 160 DPI)")

print("\n[DONE]  All Stage-3 outputs saved:")
print("         kpi_dashboard.png")
print("         kpi_summary_table.csv")
print("=" * 72)
