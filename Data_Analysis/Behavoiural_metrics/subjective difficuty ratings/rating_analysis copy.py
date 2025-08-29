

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
    "*","trial_*","main_1.csv"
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
    if not isinstance(s, str): return np.nan
    s = (s.replace("\u00A0"," ").replace("\u202F"," ").replace("\u2009"," ")
           .replace("—","-").replace("–","-"))
    x = re.sub(r"\s+"," ",s.strip().lower())
    if "complete" in x and "dark" in x: return LIGHTING_ORDER[0]
    if "rather dark" in x or ("dark" in x and ("10-50" in x or "10 - 50" in x)): return LIGHTING_ORDER[1]
    if "low light" in x or "200" in x: return LIGHTING_ORDER[2]
    if "rather bright" in x or ("300" in x and "500" in x): return LIGHTING_ORDER[3]
    if "bright light" in x or "1000" in x: return LIGHTING_ORDER[4]
    if re.search(r"0\s*[-–]\s*5", x): return LIGHTING_ORDER[0]
    if re.search(r"10\s*[-–]\s*50", x): return LIGHTING_ORDER[1]
    if "200" in x: return LIGHTING_ORDER[2]
    if re.search(r"300\s*[-–]\s*500", x): return LIGHTING_ORDER[3]
    if "1000" in x: return LIGHTING_ORDER[4]
    return np.nan

to_num = lambda s: pd.to_numeric(s, errors="coerce")

def first_int_1_to_5_from_any_cell(row):
    """Parse any 1–5 digit from a text row (for footer-style 'Difficulty rating: X')."""
    for val in row.astype(str):
        m = re.search(r"(?<!\d)([1-5])(?!\d)", val.strip())
        if m: return int(m.group(1))
    return np.nan

def any_col_contains(df, pattern):
    obj = df.select_dtypes(include="object").copy()
    for c in obj.columns:
        obj[c] = (obj[c].astype(str)
                    .str.replace("\u00A0|\u202F|\u2009"," ", regex=True))
    mask = pd.Series(False, index=df.index)
    for c in obj.columns:
        mask |= obj[c].str.contains(pattern, regex=True, case=False, na=False)
    return mask

# ----- Load -----
files = glob.glob(DATA_GLOB)
print(f"Found {len(files)} main_1.csv files.")
if not files: raise FileNotFoundError("No CSVs found.")

dfs = []
for f in files:
    d = pd.read_csv(f)
    d.columns = [c.strip() for c in d.columns]
    for c in d.select_dtypes(include="object").columns:
        d[c] = (d[c].astype(str)
                  .str.replace("\u00A0|\u202F|\u2009"," ", regex=True)
                  .str.replace("—|–","-", regex=True))
    d["Trial"]       = os.path.basename(os.path.dirname(f))
    d["Participant"] = os.path.basename(os.path.dirname(os.path.dirname(f)))
    d["SourceFile"]  = f
    dfs.append(d)

data = pd.concat(dfs, ignore_index=True)
data = data.loc[:, ~data.columns.duplicated()]
data["RowIndex"] = np.arange(len(data))

for c in ["Timestamp","Stimulus","N-back Level","Lighting Condition","Key Press","Run ID"]:
    if c not in data.columns: data[c] = np.nan
data["Timestamp"] = to_num(data["Timestamp"])

# ----- Detect rating rows (two sources)
# 1) Footer rows like "Difficulty rating: X"
footer_mask = any_col_contains(data, r"(?i)\bdifficulty\W*rating\b")
footer_rows = data[footer_mask].copy()
footer_rows["rating"] = footer_rows.apply(first_int_1_to_5_from_any_cell, axis=1)

# 2) Numeric keypress rows (1–5) near/after rating prompt
stim = data["Stimulus"].astype(str).str.strip()
is_numeric_key   = data["Key Press"].astype(str).str.fullmatch(r"[1-5]")
mentions_rating  = stim.str.contains(r"(?i)difficulty|rating", na=False)
unknown_light    = data["Lighting Condition"].isna()
keypress_rows = data[is_numeric_key & (mentions_rating | unknown_light)].copy()
keypress_rows["rating"] = pd.to_numeric(keypress_rows["Key Press"], errors="coerce")

rating_rows = pd.concat([footer_rows, keypress_rows], ignore_index=True).dropna(subset=["rating"])

# ----- Attach context: last seen N-back and Lighting before the rating row
def last_seen_context(row):
    pid, trial, ridx = row["Participant"], row["Trial"], row["RowIndex"]
    prior = data[(data["Participant"]==pid) & (data["Trial"]==trial) & (data["RowIndex"]<ridx)]
    nb_last = pd.to_numeric(prior["N-back Level"], errors="coerce").dropna()
    if not nb_last.empty:
        nb = int(nb_last.iloc[-1])
    elif not prior.empty and pd.to_numeric(prior["N-back Level"], errors="coerce").notna().any():
        nb = int(pd.to_numeric(prior["N-back Level"], errors="coerce").mode().iloc[0])
    else:
        nb = np.nan
    lc = prior["Lighting Condition"].dropna()
    lighting = lc.mode().iloc[0] if not lc.empty else np.nan
    return pd.Series({"N-back Level": nb, "Lighting Condition": lighting})

if not rating_rows.empty:
    ctx = rating_rows.apply(last_seen_context, axis=1)
    ratings = pd.concat([rating_rows[["Participant","Trial","RowIndex","Timestamp","rating"]].reset_index(drop=True),
                         ctx.reset_index(drop=True)], axis=1)
else:
    ratings = pd.DataFrame(columns=["Participant","Trial","RowIndex","Timestamp","rating","N-back Level","Lighting Condition"])

# ----- Clean ratings -----
ratings = ratings.loc[:, ~ratings.columns.duplicated()]
if not ratings.empty:
    ratings["Lighting Condition"] = ratings["Lighting Condition"].apply(normalize_lighting)
    ratings = ratings.dropna(subset=["Lighting Condition","N-back Level"])
    ratings["N-back Level"] = ratings["N-back Level"].astype(int)
    ratings["Lighting Condition"] = pd.Categorical(ratings["Lighting Condition"],
                                                   categories=LIGHTING_ORDER, ordered=True)
    # Keep the last rating per Participant × Trial × N-back (one rating per run/level)
    ratings = (ratings.sort_values(["Participant","Trial","N-back Level","RowIndex"])
                     .groupby(["Participant","Trial","N-back Level"], as_index=False).tail(1))

# ----- Save tables -----
os.makedirs("outputs", exist_ok=True)
ratings_out = ratings.drop(columns=["RowIndex"], errors="ignore")
ratings_out.to_csv("outputs/difficulty_individual.csv", index=False)

if not ratings_out.empty:
    tab = (ratings_out.groupby(["Lighting Condition","N-back Level"], observed=True, as_index=False)
           .agg(mean_rating=("rating","mean"),
                sd_rating=("rating","std"),
                n=("rating","count")))
    # pretty "mean (SD)" string for reporting
    tab["mean_sd"] = tab.apply(lambda r: f"{r['mean_rating']:.1f} ({r['sd_rating']:.1f})", axis=1)
else:
    tab = pd.DataFrame(columns=["Lighting Condition","N-back Level","mean_rating","sd_rating","n","mean_sd"])

tab.to_csv("outputs/difficulty_table_by_lighting_nback.csv", index=False)
if not tab.empty:
    tab.pivot(index="N-back Level", columns="Lighting Condition", values="mean_rating") \
       .to_csv("outputs/difficulty_mean_pivot.csv")
    tab.pivot(index="N-back Level", columns="Lighting Condition", values="mean_sd") \
       .to_csv("outputs/difficulty_mean_sd_pivot.csv")

# Optional: also write an Overleaf-ready table (lccc) you can \input{}
try:
    lighting_order = LIGHTING_ORDER
    lines = []
    lines.append(r"\begin{table}[h]")
    lines.append(r"  \centering")
    lines.append(r"  \caption{Mean subjective difficulty (and SD) across lighting conditions and N-back levels (1 = easy, 5 = hard).}")
    lines.append(r"  \label{tab:difficulty}")
    lines.append(r"  \begin{tabular}{lccc}")
    lines.append(r"    \toprule")
    lines.append(r"    \textbf{Lighting condition} & \textbf{1-back} & \textbf{2-back} & \textbf{3-back} \\")
    lines.append(r"    \midrule")
    for lc in lighting_order:
        row = [lc.replace("%", r"\%")]
        for n in [1,2,3]:
            sub = tab[(tab["Lighting Condition"]==lc) & (tab["N-back Level"]==n)]
            if len(sub)==0:
                row.append("--")
            else:
                row.append(f"{sub['mean_rating'].iloc[0]:.1f} ({sub['sd_rating'].iloc[0]:.1f})")
        lines.append(f"    {row[0]} & {row[1]} & {row[2]} & {row[3]} \\\\")
    lines.append(r"    \bottomrule")
    lines.append(r"  \end{tabular}")
    lines.append(r"\end{table}")
    with open("outputs/table_difficulty.tex","w") as f:
        f.write("\n".join(lines))
    print("Wrote outputs/table_difficulty.tex")
except Exception as e:
    print("Skipped writing LaTeX table:", e)

# ----- Plot (Mean ± SD only) -----
if not ratings_out.empty:
    plt.figure(figsize=(10,6))
    ax = sns.barplot(
        data=ratings_out,
        x="Lighting Condition", y="rating",
        hue="N-back Level", hue_order=HUE_ORDER, order=LIGHTING_ORDER,
        estimator="mean", errorbar="sd",            # <-- SD only
        palette=PALETTE, saturation=1.0, linewidth=0
    )
    ax.set_ylim(1,5)
    ax.set_ylabel("Subjective difficulty (1 = easy, 5 = hard)")
    ax.set_xlabel("Lighting Condition")

    _finish(ax); plt.tight_layout()
    plt.savefig("outputs/difficulty_by_lighting_mean_sd.png", dpi=300, bbox_inches="tight")
    plt.close()
else:
    print("Skipped plots (no ratings).")
