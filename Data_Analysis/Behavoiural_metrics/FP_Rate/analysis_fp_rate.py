# -*- coding: utf-8 -*-
# analysis_fp_rate.py — False Positive (FP) Rate by Lighting × N-back
# Mean ± SD only (no 95% CI). Saves tidy CSVs + bar chart PNG.

import pandas as pd, numpy as np, glob, os, re
import matplotlib.pyplot as plt, seaborn as sns
from matplotlib.ticker import PercentFormatter
# -----------------------------
# Global style
# -----------------------------
sns.set_theme(style="white")            # clean background (no grid)
plt.rcParams["axes.facecolor"]   = "white"
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.grid"]        = False
plt.rcParams["patch.edgecolor"]  = "none"   # no bar outlines
plt.rcParams["patch.linewidth"]  = 0.0

PALETTE   = {1: "#E8D4D1", 2: "#A06F8C", 3: "#808080"}
HUE_ORDER = [1, 2, 3]
LEG_KWS = dict(title="N-back Level", loc="center left",
               bbox_to_anchor=(1.02, 0.5), borderaxespad=0.0, frameon=False)

def _full_border(ax):
    for side in ("left", "bottom", "right", "top"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color("#000")
        ax.spines[side].set_linewidth(0.8)

def _finish(ax):
    _full_border(ax)
    plt.xticks(rotation=20)
    leg = ax.legend(**LEG_KWS)
    for h in getattr(leg, "legend_handles", []):
        try: h.set_edgecolor("none")
        except Exception: pass

# -----------------------------
# Paths & constants
# -----------------------------
DATA_GLOB = os.path.join(
    "/Users/snakshatram/Downloads/Thesis/Thesis-Data-collection/participants_data",
    "*", "trial_*", "main.csv"
)

LIGHTING_ORDER = [
    "Complete Darkness (0–5 lux)",
    "Rather Dark (10–50 lux)",
    "Low Light (≈200 lux)",
    "Rather Bright (300–500 lux)",
    "Bright Light (>1000 lux)",
]

# -----------------------------
# Helpers
# -----------------------------
def normalize_lighting(s: str) -> str:
    if not isinstance(s, str): return np.nan
    x = re.sub(r"\s+", " ", s.strip().lower()).replace("–","-").replace("—","-")
    if "complete" in x and "dark" in x: return "Complete Darkness (0–5 lux)"
    if "rather dark" in x or ("dark" in x and "10" in x): return "Rather Dark (10–50 lux)"
    if "low light" in x or "200" in x: return "Low Light (≈200 lux)"
    if "rather bright" in x or ("300" in x and "500" in x): return "Rather Bright (300–500 lux)"
    if "bright light" in x or "1000" in x: return "Bright Light (>1000 lux)"
    if re.search(r"0\s*[-–]\s*5", x): return "Complete Darkness (0–5 lux)"
    if re.search(r"10\s*[-–]\s*50", x): return "Rather Dark (10–50 lux)"
    if "200" in x: return "Low Light (≈200 lux)"
    if re.search(r"300\s*[-–]\s*500", x): return "Rather Bright (300–500 lux)"
    if "1000" in x: return "Bright Light (>1000 lux)"
    return np.nan

to_num = lambda s: pd.to_numeric(s, errors="coerce")

# -----------------------------
# 1) Load
# -----------------------------
files = glob.glob(DATA_GLOB)
print(f"Found {len(files)} main.csv files.")
if not files:
    raise FileNotFoundError(f"No CSV files found at {DATA_GLOB}")

dfs = []
for f in files:
    d = pd.read_csv(f)
    d["Trial"] = os.path.basename(os.path.dirname(f))
    d["Participant"] = os.path.basename(os.path.dirname(os.path.dirname(f)))
    dfs.append(d)

data = pd.concat(dfs, ignore_index=True)
print(f"Combined rows: {len(data)}")

# -----------------------------
# 2) Normalize & types
# -----------------------------
need = ["Timestamp","Stimulus","N-back Level","Lighting Condition","Key Press","Participant","Trial"]
missing = [c for c in need if c not in data.columns]
if missing: raise ValueError(f"Missing columns: {missing}")

data["Lighting Condition"] = data["Lighting Condition"].apply(normalize_lighting)
data = data.dropna(subset=["Lighting Condition"])
data["Lighting Condition"] = pd.Categorical(data["Lighting Condition"],
                                            categories=LIGHTING_ORDER, ordered=True)
data["N-back Level"] = to_num(data["N-back Level"]).astype("Int64")
data["Timestamp"] = to_num(data["Timestamp"])
data["Pressed"]   = data["Key Press"].astype(str).str.lower().eq("space")
if "Run ID" not in data.columns: data["Run ID"] = "Run1"

# -----------------------------
# 3) Reconstruct Is_Target (N-back rule)
# -----------------------------
grp = ["Participant","Trial","Run ID","N-back Level"]
def mark_targets(df):
    df = df.sort_values("Timestamp")
    n = df["N-back Level"].iloc[0]
    if pd.isna(n) or int(n) == 0:
        df["Is_Target"] = False
        return df
    n = int(n)
    stim = df["Stimulus"].astype(str)
    df["Is_Target"] = stim.eq(stim.shift(n)).fillna(False)
    return df

data = data.groupby(grp, group_keys=False).apply(mark_targets)

# -----------------------------
# 4) False Positive (FP) rate per unit
#     FP rate = (# presses on non-targets) / (# non-targets)
# -----------------------------
data["FalseAlm"]  = (~data["Is_Target"]) & (data["Pressed"])
data["NonTarget"] = (~data["Is_Target"])

agg_keys = ["Participant","Trial","Run ID","N-back Level","Lighting Condition"]
per_unit = (data.groupby(agg_keys, observed=True)
              .agg(false_alm=("FalseAlm","sum"),
                   nontargets=("NonTarget","sum"))
              .reset_index())
per_unit["fp_rate"] = per_unit["false_alm"] / per_unit["nontargets"].replace(0, np.nan)

# -----------------------------
# 5) Save tables
# -----------------------------
os.makedirs("outputs", exist_ok=True)
per_unit.to_csv("outputs/fp_rate_individual.csv", index=False)

tab = (per_unit.groupby(["Lighting Condition","N-back Level"], observed=True, as_index=False)
       .agg(mean_fp_rate=("fp_rate","mean"),
            sd_fp_rate=("fp_rate","std"),
            n=("fp_rate","count")))
tab["mean_sd"] = tab.apply(lambda r: f"{r['mean_fp_rate']:.3f} ({r['sd_fp_rate']:.3f})", axis=1)

tab.to_csv("outputs/fp_rate_table_by_lighting_nback.csv", index=False)
tab.pivot(index="N-back Level", columns="Lighting Condition", values="mean_fp_rate") \
   .to_csv("outputs/fp_rate_mean_pivot.csv")
tab.pivot(index="N-back Level", columns="Lighting Condition", values="mean_sd") \
   .to_csv("outputs/fp_rate_mean_sd_pivot.csv")

# -----------------------------
# 6) Plot (Mean ± SD only)
# -----------------------------
# -----------------------------
# 6) Plot (Mean ± SD) — improved readability for small rates
# -----------------------------


from matplotlib.ticker import MultipleLocator, FormatStrFormatter

if per_unit["fp_rate"].notna().any():
    # smart upper bound from mean+SD, but keep proportions (not %)
    ymax = float(np.nanmax(tab["mean_fp_rate"] + tab["sd_fp_rate"]))
    ymax = np.clip(np.round(ymax * 1.25, 3), 0.06, 0.20)  # ~6%–20% in proportion units

    plt.figure(figsize=(10,6))
    ax = sns.barplot(
        data=per_unit,
        x="Lighting Condition", y="fp_rate",
        hue="N-back Level", hue_order=HUE_ORDER,
        order=LIGHTING_ORDER,
        estimator="mean", errorbar="sd",     # SD only
        palette=PALETTE, saturation=1.0, linewidth=0
    )

    # proportions on y, no bar-top labels (to match accuracy)
    ax.set_ylim(0, ymax)
    ax.yaxis.set_major_locator(MultipleLocator(0.02))     # ticks every 0.02 (=2%)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    
    ax.set_xlabel("Lighting Condition ")
    ax.set_ylabel("False Positive Rate")  # proportion, as in accuracy
    _finish(ax)
    plt.tight_layout()
    plt.savefig("outputs/fp_rate_by_lighting_mean_sd.png", dpi=300, bbox_inches="tight")
    plt.close()
else:
    print("No valid fp_rate values to plot.")