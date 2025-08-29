# -*- coding: utf-8 -*-
# analysis_rt.py — Reaction Time (ms) for correct targets by Lighting × N-back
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

# RT hygiene
MIN_RT_MS, MAX_RT_MS = 150, 2000      # ignore anticipations/outliers
TRIM_LO, TRIM_HI     = 0.05, 0.95     # used only for optional trimmed mean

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
need = ["Timestamp","Stimulus","N-back Level","Lighting Condition",
        "Key Press","Response Time","Participant","Trial"]
missing = [c for c in need if c not in data.columns]
if missing: raise ValueError(f"Missing: {missing}")

data["Lighting Condition"] = data["Lighting Condition"].apply(normalize_lighting)
data = data.dropna(subset=["Lighting Condition"])
data["Lighting Condition"] = pd.Categorical(data["Lighting Condition"],
                                            categories=LIGHTING_ORDER, ordered=True)

data["N-back Level"] = nnum(data["N-back Level"]).astype("Int64")
data["Timestamp"]    = nnum(data["Timestamp"])
data["Pressed"]      = data["Key Press"].astype(str).str.lower().eq("space")

# Response Time expected in seconds → convert to ms
data["RT_ms"] = nnum(data["Response Time"]) * 1000.0

if "Run ID" not in data.columns: data["Run ID"] = "Run1"

# ----- Targets (N-back rule) & hits -----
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

# Keep only correct target presses with reasonable RTs
hits = data[(data["Is_Target"]) & (data["Pressed"])].copy()
hits = hits.dropna(subset=["RT_ms"])
hits = hits[(hits["RT_ms"] >= MIN_RT_MS) & (hits["RT_ms"] <= MAX_RT_MS)]

# ----- Per-unit RT summaries (participant × trial × run × lighting × N)
agg_keys = ["Participant","Trial","Run ID","N-back Level","Lighting Condition"]

def summarize_group(df):
    rts = df["RT_ms"].dropna().values
    if rts.size == 0:
        return pd.Series(dict(n_hits_rt=0, mean_rt_ms=np.nan,
                              median_rt_ms=np.nan, sd_rt_ms=np.nan,
                              trimmed_mean_rt_ms=np.nan))
    lo, hi = np.quantile(rts, [TRIM_LO, TRIM_HI])
    trimmed = rts[(rts >= lo) & (rts <= hi)]
    return pd.Series(dict(
        n_hits_rt = len(rts),
        mean_rt_ms = float(np.mean(rts)),
        median_rt_ms = float(np.median(rts)),
        sd_rt_ms = float(np.std(rts, ddof=1)) if len(rts) > 1 else 0.0,
        trimmed_mean_rt_ms = float(np.mean(trimmed)) if len(trimmed) else np.nan
    ))

per_unit = hits.groupby(agg_keys, observed=True).apply(summarize_group).reset_index()

# ----- Save tables -----
os.makedirs("outputs", exist_ok=True)
per_unit.to_csv("outputs/rt_individual.csv", index=False)

# Condition summaries = mean and SD of per-unit means
tab = (per_unit.groupby(["Lighting Condition","N-back Level"], observed=True, as_index=False)
       .agg(mean_rt_ms=("mean_rt_ms","mean"),
            sd_rt_ms=("mean_rt_ms","std"),
            n=("mean_rt_ms","count")))

# pretty "mean (SD)" string for reporting (ms)
tab["mean_sd_ms"] = tab.apply(lambda r: f"{r['mean_rt_ms']:.1f} ({r['sd_rt_ms']:.1f})", axis=1)

tab.to_csv("outputs/rt_table_by_lighting_nback.csv", index=False)
tab.pivot(index="N-back Level", columns="Lighting Condition", values="mean_rt_ms") \
   .to_csv("outputs/rt_mean_pivot.csv")
tab.pivot(index="N-back Level", columns="Lighting Condition", values="mean_sd_ms") \
   .to_csv("outputs/rt_mean_sd_pivot.csv")

# ----- Plot (Mean ± SD only; bar chart) -----
if per_unit["mean_rt_ms"].notna().any():
    plt.figure(figsize=(10,6))
    ax = sns.barplot(
        data=per_unit,
        x="Lighting Condition", y="mean_rt_ms",
        hue="N-back Level", hue_order=HUE_ORDER, order=LIGHTING_ORDER,
        estimator="mean", errorbar="sd",         # <-- SD only
        palette=PALETTE, saturation=1.0, linewidth=0
    )
   
    ax.set_xlabel("Lighting Condition")
    ax.set_ylabel("Mean RT (ms)")
    _finish(ax); plt.tight_layout()
    plt.savefig("outputs/rt_by_lighting_mean_sd.png", dpi=300, bbox_inches="tight")
    plt.close()
else:
    print("No valid RT values to plot.")
