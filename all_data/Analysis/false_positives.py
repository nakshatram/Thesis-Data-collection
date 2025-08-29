"""
false_positive_analysis_ordered.py
-----------------------------------
Compute averaged false positive (FP) rates across all participants for each lighting condition and N-back level.
Generate detailed tables, statistical results, and visualizations with lighting ordered from darkest to brightest.

Run from project root:
  python Analysis/false_positive_analysis_ordered.py
"""

import os, glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import f_oneway
from statsmodels.stats.multicomp import pairwise_tukeyhsd

# ------------------------------------------------------------------ #
# 0) Paths and Configuration
# ------------------------------------------------------------------ #
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir))
DATA_DIR     = os.path.join(PROJECT_ROOT, "participants_data")
OUT_DIR      = os.path.join(PROJECT_ROOT, "fp_results_output")
os.makedirs(OUT_DIR, exist_ok=True)

# Define ordered lighting conditions (darkest to brightest)
LIGHTING_ORDER = [
    "Complete Darkness (0-5 lux)",
    "Rather Dark (10-50 lux)",
    "Low Light (≈200 lux)",
    "Rather Bright (300-500 lux)",
    "Bright Light (>1000 lux)"
]

# ------------------------------------------------------------------ #
# 1) Compute Detailed False Positive Metrics
# ------------------------------------------------------------------ #
records = []
for part_path in glob.glob(os.path.join(DATA_DIR, "*")):
    pid = os.path.basename(part_path)
    for trial_fold in glob.glob(os.path.join(part_path, "trial_*")):
        trial = os.path.basename(trial_fold)
        main_csv = os.path.join(trial_fold, "main.csv")
        if not os.path.exists(main_csv):
            continue

        df = pd.read_csv(main_csv)
        lighting = df["Lighting Condition"].iloc[0]

        for lvl in sorted(df["N-back Level"].dropna().unique()):
            n = int(lvl)
            sub = df[df["N-back Level"] == lvl].reset_index(drop=True)

            # Mark targets based on N-back rule
            sub["Is_Target"] = False
            for i in range(n, len(sub)):
                if sub.at[i, "Stimulus"] == sub.at[i - n, "Stimulus"]:
                    sub.at[i, "Is_Target"] = True

            # Compute false positives
            targets = int(sub["Is_Target"].sum())
            stimuli = len(sub)
            nontargets = stimuli - targets
            fp_count = int(((sub["Key Press"] == "space") & (~sub["Is_Target"])).sum())
            fp_rate = fp_count / nontargets if nontargets > 0 else 0.0

            records.append({
                "Participant": pid,
                "Trial": trial,
                "Lighting": lighting,
                "N-back": n,
                "False_Pos_Rate": fp_rate
            })

detail_df = pd.DataFrame(records)
# Convert Lighting to categorical with specified order
detail_df["Lighting"] = pd.Categorical(detail_df["Lighting"], categories=LIGHTING_ORDER, ordered=True)
detail_csv = os.path.join(OUT_DIR, "false_positive_detailed.csv")
detail_df.to_csv(detail_csv, index=False)
print(f"Wrote detailed FP data → {detail_csv}")

# ------------------------------------------------------------------ #
# 2) Pivot Tables for Summary Statistics
# ------------------------------------------------------------------ #
pivot_mean = detail_df.pivot_table(
    index="Lighting",
    columns="N-back",
    values="False_Pos_Rate",
    aggfunc="mean"
).reindex(LIGHTING_ORDER).round(3)
pivot_std = detail_df.pivot_table(
    index="Lighting",
    columns="N-back",
    values="False_Pos_Rate",
    aggfunc="std"
).reindex(LIGHTING_ORDER).round(3)
# Combine mean and std into a single DataFrame
combined = pd.DataFrame(index=pivot_mean.index, columns=pivot_mean.columns)
for idx in pivot_mean.index:
    for col in pivot_mean.columns:
        combined.at[idx, col] = f"{pivot_mean.at[idx, col]} ({pivot_std.at[idx, col]})"
combined_csv = os.path.join(OUT_DIR, "False_Pos_Rate_summary_table_for_report.csv")
combined.to_csv(combined_csv)
print(f"Wrote summary table for FP Rate → {combined_csv}")
print(f"Preview of FP Rate summary (Mean (SD)):\n", combined.head())

# ------------------------------------------------------------------ #
# 3) Statistical Tests (ANOVA for Lighting and N-back)
# ------------------------------------------------------------------ #
stats_file = os.path.join(OUT_DIR, "fp_statistical_results.txt")
with open(stats_file, 'w') as f:
    f.write("ANOVA for False_Pos_Rate by Lighting:\n")
    groups = [detail_df[detail_df["Lighting"] == val]["False_Pos_Rate"] for val in LIGHTING_ORDER]
    f_stat, p_val = f_oneway(*groups)
    f.write(f"F={f_stat:.3f}, p={p_val:.3f}\n")
    if p_val < 0.05:
        tukey = pairwise_tukeyhsd(detail_df["False_Pos_Rate"], detail_df["Lighting"])
        f.write(f"Tukey HSD for False_Pos_Rate by Lighting:\n{tukey.summary()}\n")
    f.write("ANOVA for False_Pos_Rate by N-back:\n")
    groups = [detail_df[detail_df["N-back"] == val]["False_Pos_Rate"] for val in sorted(detail_df["N-back"].unique())]
    f_stat, p_val = f_oneway(*groups)
    f.write(f"F={f_stat:.3f}, p={p_val:.3f}\n")
    if p_val < 0.05:
        tukey = pairwise_tukeyhsd(detail_df["False_Pos_Rate"], detail_df["N-back"])
        f.write(f"Tukey HSD for False_Pos_Rate by N-back:\n{tukey.summary()}\n")
print(f"Wrote statistical results → {stats_file}")

# ------------------------------------------------------------------ #
# 4) Essential Visualizations (Ordered by Lighting)
# ------------------------------------------------------------------ #
sns.set(style="whitegrid")
metric = "False_Pos_Rate"
# A) Bar Chart with Error Bars by Lighting and N-back
plt.figure(figsize=(12, 6))
sns.barplot(x="Lighting", y=metric, hue="N-back", data=detail_df,
            hue_order=sorted(detail_df["N-back"].unique()), order=LIGHTING_ORDER, errorbar="sd")
plt.title(f"Mean {metric.replace('_', ' ')} by Lighting and N-back (with SD Error Bars)")
plt.ylabel(metric.replace("_", " "))
plt.xticks(rotation=45, ha="right")
plt.legend(title="N-back")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, f"{metric}_barplot_with_error_bars.png"), dpi=300)
plt.close()

# B) Boxplot by Lighting and N-back for Distribution
plt.figure(figsize=(12, 6))
sns.boxplot(x="Lighting", y=metric, hue="N-back", data=detail_df,
            hue_order=sorted(detail_df["N-back"].unique()), order=LIGHTING_ORDER)
plt.title(f"{metric.replace('_', ' ')} Distribution by Lighting and N-back")
plt.ylabel(metric.replace("_", " "))
plt.xticks(rotation=45, ha="right")
plt.legend(title="N-back")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, f"{metric}_boxplot_by_light_and_nback.png"), dpi=300)
plt.close()

print("All FP analyses and visualizations completed. Check output directory for results.")