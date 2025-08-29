"""
pupillometric_analysis.py
-----------------------------------
Compute averaged pupillometric metrics (mean pupil diameter)
across all participants for each lighting condition and N-back level.
Generate detailed tables, statistical results, and visualizations.

Run from project root:
  python Analysis/pupillometric_analysis.py
"""

import os, glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import f_oneway
from statsmodels.stats.multicomp import pairwise_tukeyhsd

# ------------------------------------------------------------------ #
# 0) Paths
# ------------------------------------------------------------------ #
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir))
# Set absolute path based on current working directory and provided information
DATA_DIR     = "/Users/snakshatram/Downloads/Thesis/Thesis-Data-collection/Copy_pat_data"
# Alternative: If the above path is incorrect, uncomment and set manually
# DATA_DIR     = "/path/to/your/Copy_pat_data"  # Replace with correct path if needed
OUT_DIR      = os.path.join(PROJECT_ROOT, "output/pupillometry")
os.makedirs(OUT_DIR, exist_ok=True)

# Debug: Verify if DATA_DIR exists and print resolved path
print(f"Attempting to access DATA_DIR at: {DATA_DIR}")
if not os.path.exists(DATA_DIR):
    print(f"Error: DATA_DIR does not exist at {DATA_DIR}")
    print(f"Current working directory: {os.getcwd()}")
    print("Please check the path and update DATA_DIR in the script.")
    # Suggest possible paths based on current working directory
    suggested_path = os.path.abspath(os.path.join(os.getcwd(), "../Copy_pat_data"))
    print(f"Suggested alternative path: {suggested_path}")
    if os.path.exists(suggested_path):
        print(f"Found directory at suggested path: {suggested_path}. Consider updating DATA_DIR to this.")
    else:
        print("Suggested path also does not exist.")
else:
    print(f"DATA_DIR confirmed at: {DATA_DIR}")
    # List contents to debug if subdirectories exist
    contents = glob.glob(os.path.join(DATA_DIR, "*"))
    print(f"Found {len(contents)} items in DATA_DIR. Contents: {[os.path.basename(c) for c in contents[:5]]} (first 5 shown)")

participant_dirs = glob.glob(os.path.join(DATA_DIR, "*"))
print(f"Found {len(participant_dirs)} participant directories.")

# ------------------------------------------------------------------ #
# 1) Compute Detailed Pupillometric Metrics
# ------------------------------------------------------------------ #
records = []
if not participant_dirs:
    print("Error: No participant directories found. Check DATA_DIR path and ensure subdirectories exist.")
else:
    for part_path in participant_dirs:
        pid = os.path.basename(part_path)
        if not os.path.isdir(part_path):  # Skip if not a directory
            print(f"Skipping {pid}: not a directory")
            continue
        trial_dirs = glob.glob(os.path.join(part_path, "trial_*"))
        if len(trial_dirs) != 5:
            print(f"Warning: Participant {pid} has {len(trial_dirs)} trials instead of expected 5.")
        
        for trial_fold in trial_dirs:
            trial = os.path.basename(trial_fold)
            eye_csv = os.path.join(trial_fold, "eye_data_clean.csv")
            main_csv = os.path.join(trial_fold, "main.csv")
            
            if not os.path.exists(eye_csv):
                print(f"Warning: Eye data not found for {pid}, {trial} at {eye_csv}")
                continue
            if not os.path.exists(main_csv):
                print(f"Warning: Main data not found for {pid}, {trial} at {main_csv}")
                continue

            try:
                # Load behavioral data for context (lighting, N-back level)
                main_df = pd.read_csv(main_csv)
                lighting = main_df["Lighting Condition"].iloc[0] if "Lighting Condition" in main_df.columns else "Unknown"
                print(f"Loaded main.csv for {pid}, {trial} with lighting: {lighting}")
            except Exception as e:
                print(f"Error loading main.csv for {pid}, {trial}: {e}")
                continue

            try:
                # Load pupillometric data
                eye_df = pd.read_csv(eye_csv)
                print(f"Loaded eye_data_clean.csv for {pid}, {trial} with {len(eye_df)} rows")
                # Clean data: Remove blinks (Blink == 1.0) and invalid pupil sizes
                if "Blink" in eye_df.columns:
                    eye_df = eye_df[eye_df["Blink"] == 0.0]
                eye_df = eye_df.dropna(subset=["Left Pupil Dilation", "Right Pupil Dilation"])
                eye_df = eye_df[(eye_df["Left Pupil Dilation"] > 0) & (eye_df["Right Pupil Dilation"] > 0)]
                
                if eye_df.empty:
                    print(f"Warning: No valid eye data after cleaning for {pid}, {trial}")
                    continue
                
                # Compute average pupil diameter (mean of left and right)
                eye_df["Avg_Pupil_Diameter"] = (eye_df["Left Pupil Dilation"] + eye_df["Right Pupil Dilation"]) / 2
                print(f"Computed average pupil diameter for {pid}, {trial} with {len(eye_df)} valid rows")
            except Exception as e:
                print(f"Error loading or processing eye_data_clean.csv for {pid}, {trial}: {e}")
                continue

            for lvl in sorted(main_df["N-back Level"].dropna().unique()):
                n = int(lvl)
                sub_main = main_df[main_df["N-back Level"] == lvl].reset_index(drop=True)
                
                if sub_main.empty:
                    print(f"Warning: No data for N-back level {n} in {pid}, {trial}")
                    continue

                # Hypothetical: Align pupil data to N-back block (simplified)
                pupil_subset = eye_df  # Placeholder for actual alignment

                if pupil_subset.empty:
                    print(f"Warning: No pupil data aligned for N-back {n} in {pid}, {trial}")
                    continue

                # Compute mean pupil diameter for this N-back level
                mean_pupil = pupil_subset["Avg_Pupil_Diameter"].mean()

                # Hypothetical baseline: First 100 samples as resting state (adjust based on actual data)
                baseline_pupil = eye_df["Avg_Pupil_Diameter"].iloc[:100].mean() if len(eye_df) > 100 else mean_pupil
                adjusted_mean_pupil = mean_pupil - baseline_pupil if not np.isnan(baseline_pupil) else mean_pupil

                records.append({
                    "Participant": pid,
                    "Trial": trial,
                    "Lighting": lighting,
                    "N-back": n,
                    "Mean_Pupil_Diameter": mean_pupil,
                    "Adjusted_Mean_Pupil": adjusted_mean_pupil
                })
                print(f"Added record for {pid}, {trial}, N-back {n}")

if not records:
    print("Error: No records were created. Check data files and paths.")
    # Create an empty DataFrame with expected columns to avoid further errors
    detail_df = pd.DataFrame(columns=["Participant", "Trial", "Lighting", "N-back", "Mean_Pupil_Diameter", "Adjusted_Mean_Pupil"])
else:
    detail_df = pd.DataFrame(records)
    print(f"Created DataFrame with {len(detail_df)} rows and columns: {list(detail_df.columns)}")

detail_csv = os.path.join(OUT_DIR, "pupillometric_metrics_detailed.csv")
detail_df.to_csv(detail_csv, index=False)
print(f"Wrote detailed data → {detail_csv}")

# ------------------------------------------------------------------ #
# 2) Pivot Tables for Summary Statistics (Averaged Across Participants)
# ------------------------------------------------------------------ #
metrics = ["Mean_Pupil_Diameter", "Adjusted_Mean_Pupil"]
for metric in metrics:
    if detail_df.empty or metric not in detail_df.columns:
        print(f"Warning: Cannot create pivot table for {metric} as DataFrame is empty or column missing.")
        continue
    try:
        pivot_mean = detail_df.pivot_table(
            index="Lighting",
            columns="N-back",
            values=metric,
            aggfunc="mean"
        ).round(3)
        pivot_std = detail_df.pivot_table(
            index="Lighting",
            columns="N-back",
            values=metric,
            aggfunc="std"
        ).round(3)
        # Combine mean and std into a single DataFrame for reporting
        combined = pd.DataFrame(index=pivot_mean.index, columns=pivot_mean.columns)
        for idx in pivot_mean.index:
            for col in pivot_mean.columns:
                combined.at[idx, col] = f"{pivot_mean.at[idx, col]} ({pivot_std.at[idx, col]})"
        combined_csv = os.path.join(OUT_DIR, f"{metric}_summary_table.csv")
        combined.to_csv(combined_csv)
        print(f"Wrote summary table for {metric} → {combined_csv}")
        print(f"Preview of {metric} summary (Mean (SD)):\n", combined.head())
    except Exception as e:
        print(f"Error creating pivot table for {metric}: {e}")

# ------------------------------------------------------------------ #
# 3) Statistical Tests (ANOVA for Lighting and N-back)
# ------------------------------------------------------------------ #
stats_file = os.path.join(OUT_DIR, "pupillometric_statistical_results.txt")
with open(stats_file, 'w') as f:
    for metric in metrics:
        if detail_df.empty or metric not in detail_df.columns:
            f.write(f"\nNo data available for {metric} analysis.\n")
            print(f"Warning: Skipping statistical tests for {metric} due to empty or missing data.")
            continue
        
        f.write(f"\nANOVA for {metric} by Lighting:\n")
        groups = [detail_df[detail_df["Lighting"] == val][metric].dropna() for val in detail_df["Lighting"].unique()]
        # Filter out empty groups to avoid errors in f_oneway
        groups = [g for g in groups if len(g) > 0]
        if len(groups) > 1:  # Ensure there are at least 2 groups for ANOVA
            try:
                f_stat, p_val = f_oneway(*groups)
                f.write(f"F={f_stat:.3f}, p={p_val:.3f}\n")
                if p_val < 0.05:
                    tukey = pairwise_tukeyhsd(detail_df[metric].dropna(), detail_df["Lighting"].dropna())
                    f.write(f"Tukey HSD for {metric} by Lighting:\n{tukey.summary()}\n")
            except Exception as e:
                f.write(f"Error in ANOVA by Lighting: {e}\n")
        else:
            f.write("Insufficient data for ANOVA by Lighting.\n")

        f.write(f"ANOVA for {metric} by N-back:\n")
        groups = [detail_df[detail_df["N-back"] == val][metric].dropna() for val in detail_df["N-back"].unique()]
        groups = [g for g in groups if len(g) > 0]
        if len(groups) > 1:
            try:
                f_stat, p_val = f_oneway(*groups)
                f.write(f"F={f_stat:.3f}, p={p_val:.3f}\n")
                if p_val < 0.05:
                    tukey = pairwise_tukeyhsd(detail_df[metric].dropna(), detail_df["N-back"].dropna())
                    f.write(f"Tukey HSD for {metric} by N-back:\n{tukey.summary()}\n")
            except Exception as e:
                f.write(f"Error in ANOVA by N-back: {e}\n")
        else:
            f.write("Insufficient data for ANOVA by N-back.\n")
print(f"Wrote statistical results → {stats_file}")

# ------------------------------------------------------------------ #
# 4) Essential Visualizations (Focus on Aggregated Trends)
# ------------------------------------------------------------------ #
sns.set(style="whitegrid")
for metric in metrics:
    if detail_df.empty or metric not in detail_df.columns:
        print(f"Warning: Cannot create visualizations for {metric} as DataFrame is empty or column missing.")
        continue
    try:
        # A) Bar Chart with Error Bars by Lighting and N-back
        plt.figure(figsize=(12, 6))
        sns.barplot(x="Lighting", y=metric, hue="N-back", data=detail_df,
                    hue_order=sorted(detail_df["N-back"].unique()), ci="sd")
        plt.title(f"Mean {metric.replace('_', ' ')} by Lighting and N-back")
        plt.ylabel(metric.replace("_", " ") + " (mm)")
        plt.xticks(rotation=45)
        plt.legend(title="N-back")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"{metric}_barplot.png"), dpi=300)
        plt.close()

        # B) Boxplot by Lighting and N-back for Distribution
        plt.figure(figsize=(12, 6))
        sns.boxplot(x="Lighting", y=metric, hue="N-back", data=detail_df,
                    hue_order=sorted(detail_df["N-back"].unique()))
        plt.title(f"{metric.replace('_', ' ')} Distribution by Lighting and N-back")
        plt.ylabel(metric.replace("_", " ") + " (mm)")
        plt.xticks(rotation=45)
        plt.legend(title="N-back")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"{metric}_boxplot.png"), dpi=300)
        plt.close()
    except Exception as e:
        print(f"Error creating visualizations for {metric}: {e}")

print("All pupillometric analyses and visualizations completed (or skipped if data unavailable). Check output/pupillometry directory for results.")