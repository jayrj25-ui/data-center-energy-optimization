"""
================================================================================
FILE 00 — GOOGLE COLAB ONE-CLICK RUNNER
================================================================================
PURPOSE
  Runs the complete 3-stage pipeline (dataset generation -> optimization ->
  KPI analysis) in one command. This is the ONLY file you need to execute
  directly; it calls the other three in the correct order.

HOW TO USE IN GOOGLE COLAB
  1. Create a new Colab notebook.
  2. Upload these 4 files using the Colab file browser (left sidebar, folder
     icon -> upload):
       00_colab_runner.py
       01_generate_dataset.py
       02_optimization_model.py
       03_analysis_and_kpis.py
  3. In a code cell, run:
       !python 00_colab_runner.py
  4. Wait ~3-4 minutes. The dashboard image will display automatically at
     the end of the run.

OUTPUT FILES (appear in the Colab file browser when done)
  datacenter_input_2022.csv       8,760-row input dataset (Stage 1)
  datacenter_optimized_2022.csv   full results incl. all KPIs (Stage 2)
  kpi_dashboard.png               12-panel professional dashboard (Stage 3)
  kpi_summary_table.csv           KPI comparison table (Stage 3)

TOTAL RUNTIME : ~3-4 minutes on standard Colab CPU runtime (no GPU needed —
                this is a Linear Program, not a neural network).
================================================================================
"""

import subprocess, sys, os, time

BANNER = """
================================================================================
   DATA CENTER ENERGY MANAGEMENT OPTIMIZATION FRAMEWORK -- 2022
   Three-Stage Pipeline:  Dataset -> Optimization Model -> KPI Analysis
================================================================================
"""
print(BANNER)
t_start = time.time()

# ─────────────────────────────────────────────────────────────────────────────
# STEP 0 — Install dependencies
# ─────────────────────────────────────────────────────────────────────────────
print("STEP 0  Installing dependencies (cvxpy, highspy, scipy)...")
install_cmd = [sys.executable, "-m", "pip", "install",
               "cvxpy", "highspy", "numpy", "pandas", "scipy", "matplotlib",
               "-q", "--no-warn-script-location"]
r0 = subprocess.run(install_cmd, capture_output=True, text=True)
if r0.returncode != 0:
    print("        Standard install blocked — retrying with --break-system-packages")
    r0b = subprocess.run(install_cmd + ["--break-system-packages"], capture_output=True, text=True)
    if r0b.returncode != 0:
        print("ERROR installing dependencies:\n", r0b.stderr); sys.exit(1)
print("        Done.\n")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Generate input dataset
# ─────────────────────────────────────────────────────────────────────────────
print("STEP 1  Generating 8,760-hour input dataset (01_generate_dataset.py)...")
r1 = subprocess.run([sys.executable, "01_generate_dataset.py"], capture_output=True, text=True)
print(r1.stdout)
if r1.returncode != 0:
    print("ERROR in Stage 1:\n", r1.stderr); sys.exit(1)
print("        datacenter_input_2022.csv created.\n")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Run optimization model
# ─────────────────────────────────────────────────────────────────────────────
print("STEP 2  Running the optimization model (02_optimization_model.py)...")
print("        This solves all 8,760 hourly LPs — takes ~2-3 minutes.\n")
r2 = subprocess.run([sys.executable, "02_optimization_model.py"], capture_output=True, text=True)
print(r2.stdout)
if r2.returncode != 0:
    print("ERROR in Stage 2:\n", r2.stderr); sys.exit(1)
print("        datacenter_optimized_2022.csv created.\n")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — KPI analysis and dashboard
# ─────────────────────────────────────────────────────────────────────────────
print("STEP 3  Computing KPIs and rendering dashboard (03_analysis_and_kpis.py)...")
r3 = subprocess.run([sys.executable, "03_analysis_and_kpis.py"], capture_output=True, text=True)
print(r3.stdout)
if r3.returncode != 0:
    print("ERROR in Stage 3:\n", r3.stderr); sys.exit(1)
print("        kpi_dashboard.png and kpi_summary_table.csv created.\n")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3b — Simple, separate charts (one chart per KPI, for reports/slides)
# ─────────────────────────────────────────────────────────────────────────────
print("STEP 3b Generating 8 simple individual charts (04_simple_charts.py)...")
r3b = subprocess.run([sys.executable, "04_simple_charts.py"], capture_output=True, text=True)
print(r3b.stdout)
if r3b.returncode != 0:
    print("ERROR in Stage 3b:\n", r3b.stderr); sys.exit(1)
print("        charts/01_it_power.png ... charts/08_kpi_summary.png created.\n")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — Display charts inline (Colab only)
# ─────────────────────────────────────────────────────────────────────────────
print("STEP 4  Displaying charts...\n")
try:
    from IPython.display import Image, display
    chart_files = [
        "charts/01_it_power.png", "charts/02_operating_cost.png",
        "charts/03_carbon_emissions.png", "charts/04_ups_soc.png",
        "charts/05_solar_vs_grid.png", "charts/06_server_consolidation.png",
        "charts/07_pue_vs_temperature.png", "charts/08_kpi_summary.png",
    ]
    for cf in chart_files:
        if os.path.exists(cf):
            display(Image(cf))
except ImportError:
    print("        (Not running inside IPython/Colab — open the charts/ folder manually)")

# ─────────────────────────────────────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
import pandas as pd
if os.path.exists("kpi_summary_table.csv"):
    kpi = pd.read_csv("kpi_summary_table.csv")
    print("\n" + "=" * 72)
    print("  FINAL KPI SUMMARY")
    print("=" * 72)
    for _, row in kpi.iterrows():
        if pd.notna(row["Saving_pct"]):
            print(f"  {str(row['KPI']):<40} {row['Saving_pct']:>7.1f}% improvement")
    print("=" * 72)

elapsed = time.time() - t_start
print(f"\nPIPELINE COMPLETE in {elapsed/60:.1f} minutes. Output files:")
for f in ["datacenter_input_2022.csv", "datacenter_optimized_2022.csv",
          "kpi_dashboard.png", "kpi_summary_table.csv"]:
    size = os.path.getsize(f) if os.path.exists(f) else 0
    print(f"    {f:<40} {size/1024:>10.0f} KB")
print(f"    {'charts/ (8 individual PNGs)':<40} {'~' + str(round(sum(os.path.getsize(f'charts/{x}') for x in os.listdir('charts'))/1024)) + ' KB' if os.path.exists('charts') else 'N/A'}")
