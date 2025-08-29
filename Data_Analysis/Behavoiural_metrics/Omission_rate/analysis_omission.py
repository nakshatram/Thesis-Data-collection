# -*- coding: utf-8 -*-
# analysis_omission_rate.py — Omission Rate (misses / targets) by Lighting × N-back
# Mean ± SD only (no 95% CI). Saves tidy CSVs + bar chart PNG.

import pandas as pd, numpy as np, glob, os, re
import matplotlib.pyplot as plt, seaborn as sns

# ----- Style -----
sns.set_theme(style="white")
plt.rcParams["axes.facecolor"]   = "white"
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.grid"]        = False
plt.rcParams["patch.edgecolor"]  = "none"
plt.rcParams["patch.linewidth"]  = 0.0

PALETTE   = {1:"#E8D4D1", 2:"#A06F8C", 3:"#808080"}
HUE_ORDER = [1,2,3]
LEG_KWS   = dict(title="N-back Level", loc="center left",
                 bbox_to_anchor=(1.02,0.5), borderaxespad=0.0, frameon=False)

def _full_border(ax):
    for s in ("left","bottom","right","top"):
        ax.spines[s].set_visible(True); ax.spines[s].set_color("#000"); ax.spines[s].set_linewidth(0.8)

def _finish(ax):
    _full_border(ax); plt.xticks(rotation=20)
    leg = ax.legend(**LEG_KWS)
    for h in getattr(leg,"legend_handles",[]):
        try: h.set_edgecolor("none")
        except: pass

# ----- Paths/const -----
DATA_GLOB = os.path.join(
    "/Users/snakshatram/Downloads/Thesis/Thesis-Data-collection/participants_data",
    "*","trial_*","main.csv"
)
LIGHTING_ORDER = [
    "Complete Darkness (0–5 lux)",
    "Rather Dark (10–50 lux)",
    "Low Light (≈200 lux)",
    "Rather Bright (300–500 lux)",
    "Bright Light (>1000 lux)",
]

# ----- Helpers -----
def normalize_lighting(s):
    if not isinstance(s,str): return np.nan
    x = re.sub(r"\s+"," ",s.strip().lower()).replace("—","-").replace("–","-")
    if "complete" in x and "dark" in x: return LIGHTING_ORDER[0]
    if "rather dark" in x or ("dark" in x and "10" in x): return LIGHTING_ORDER[1]
    if "low light" in x or "200" in x: return LIGHTING_ORDER[2]
    if "rather bright" in x or ("300" in x and "500" in x): return LIGHTING_ORDER[3]
    if "bright light" in x or "1000" in x: return LIGHTING_ORDER[4]
    if re.search(r"0\s*[-–]\s*5",x): return LIGHTING_ORDER[0]
    if re.search(r"10\s*[-–]\s*50",x): return LIGHTING_ORDER[1]
    if "200" in x: return LIGHTING_ORDER[2]
    if re.search(r"300\s*[-–]\s*500",x): return LIGHTING_ORDER[3]
    if "1000" in x: return LIGHTING_ORDER[4]
    return np.nan

nnum = lambda s: pd.to_numeric(s, errors="coerce")

# ----- Load -----
files = glob.glob(DATA_GLOB)
print(f"Found {len(files)} main.csv files.")
if not files: raise FileNotFoundError("No CSVs found.")

dfs = []
for f in files:
    d = pd.read_csv(f)
    d["Trial"] = os.path.basename(os.path.dirname(f))
    d["Participant"] = os.path.basename(os.path.dirname(os.path.dirname(f)))
    dfs.append(d)
data = pd.concat(dfs, ignore_index=True)
print(f"Combined rows: {len(data)}")

# ----- Clean -----
need = ["Timestamp","Stimulus","N-back Level","Lighting Condition","Key Press","Participant","Trial"]
missing = [c for c in need if c not in data.columns]
if missing: raise ValueError(f"Missing: {missing}")

data["Lighting Condition"] = data["Lighting Condition"].apply(normalize_lighting)
data = data.dropna(subset=["Lighting Condition"])
data["Lighting Condition"] = pd.Categorical(data["Lighting Condition"], categories=LIGHTING_ORDER, ordered=True)

data["N-back Level"] = nnum(data["N-back Level"]).astype("Int64")
data["Timestamp"]    = nnum(data["Timestamp"])
data["Pressed"]      = data["Key Press"].astype(str).str.lower().eq("space")
if "Run ID" not in data.columns: data["Run ID"] = "Run1"

# ----- Targets (N-back rule) -----
grp = ["Participant","Trial","Run ID","N-back Level"]
def mark_targets(df):
    df = df.sort_values("Timestamp")
    n = df["N-back Level"].iloc[0]
    if pd.isna(n) or int(n)==0:
        df["Is_Target"] = False; return df
    n = int(n)
    stim = df["Stimulus"].astype(str)
    df["Is_Target"] = stim.eq(stim.shift(n)).fillna(False)
    return df

data = data.groupby(grp, group_keys=False).apply(mark_targets)

# ----- Omission rate per unit -----
data["Hit"]  =  data["Is_Target"] &  data["Pressed"]
data["Miss"] =  data["Is_Target"] & ~data["Pressed"]

agg_keys = ["Participant","Trial","Run ID","N-back Level","Lighting Condition"]
per_unit = (data.groupby(agg_keys, observed=True)
              .agg(targets=("Is_Target","sum"),
                   misses=("Miss","sum"))
              .reset_index())

per_unit["omission_rate"] = per_unit["misses"] / per_unit["targets"].replace(0, np.nan)

# ----- Save tables -----
os.makedirs("outputs", exist_ok=True)
per_unit.to_csv("outputs/omission_rate_individual.csv", index=False)

tab = (per_unit.groupby(["Lighting Condition","N-back Level"], observed=True, as_index=False)
       .agg(mean_omission=("omission_rate","mean"),
            sd_omission=("omission_rate","std"),
            n=("omission_rate","count")))

# pretty "mean (SD)" string for reporting
tab["mean_sd"] = tab.apply(lambda r: f"{r['mean_omission']:.3f} ({r['sd_omission']:.3f})", axis=1)

tab.to_csv("outputs/omission_rate_table_by_lighting_nback.csv", index=False)
tab.pivot(index="N-back Level", columns="Lighting Condition", values="mean_omission") \
   .to_csv("outputs/omission_rate_mean_pivot.csv")
tab.pivot(index="N-back Level", columns="Lighting Condition", values="mean_sd") \
   .to_csv("outputs/omission_rate_mean_sd_pivot.csv")

# ----- Plot (Mean ± SD only; no boxplot) -----
if per_unit["omission_rate"].notna().any():
    plt.figure(figsize=(10,6))
    ax = sns.barplot(
        data=per_unit,
        x="Lighting Condition", y="omission_rate",
        hue="N-back Level", hue_order=HUE_ORDER, order=LIGHTING_ORDER,
        estimator="mean", errorbar="sd",        # <-- SD only
        palette=PALETTE, saturation=1.0, linewidth=0
    )
   
    ax.set_xlabel("Lighting Condition ")
    ax.set_ylabel("Omission Rate")            # proportion in [0,1]
    ax.set_ylim(0, 1)
    _finish(ax); plt.tight_layout()
    plt.savefig("outputs/omission_rate_by_lighting_mean_sd.png", dpi=300, bbox_inches="tight")
    plt.close()
else:
    print("No valid omission_rate values to plot.")
