# save as: audit_lighting_labels.py
import pandas as pd
import numpy as np
import glob, os, re
from difflib import SequenceMatcher

# ---- CONFIG ----
DATA_ROOT = "/Users/snakshatram/Downloads/Thesis/Thesis-Data-collection/participants_data"
GLOB = os.path.join(DATA_ROOT, "*", "trial_*", "main.csv")
OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)

CANONICAL = [
    "Complete Darkness (0–5 lux)",
    "Rather Dark (10–50 lux)",
    "Low Light (≈200 lux)",
    "Rather Bright (300–500 lux)",
    "Bright Light (>1000 lux)",
]

def normalize_label(s: str) -> str:
    if not isinstance(s, str):
        return np.nan
    x = s.strip()
    xl = x.lower()
    # normalize whitespace & dash variants
    xl = re.sub(r"\s+", " ", xl)
    xl = xl.replace("—", "-").replace("–", "-")  # unify to ascii hyphen for matching

    # direct patterns
    if "complete" in xl and "dark" in xl and ("0-5" in xl or "0 – 5" in xl or "0–5" in xl):
        return "Complete Darkness (0–5 lux)"
    if "rather dark" in xl or ("dark" in xl and ("10-50" in xl or "10–50" in xl)):
        return "Rather Dark (10–50 lux)"
    if "low light" in xl or "200" in xl:
        return "Low Light (≈200 lux)"
    if "rather bright" in xl or ("300" in xl and "500" in xl):
        return "Rather Bright (300–500 lux)"
    if "bright light" in xl or "1000" in xl:
        return "Bright Light (>1000 lux)"

    # fallback via fuzzy matching
    best = None
    best_score = 0.0
    for c in CANONICAL:
        score = SequenceMatcher(None, x.lower(), c.lower()).ratio()
        if score > best_score:
            best, best_score = c, score
    # only accept if reasonably close
    if best_score >= 0.72:
        return best

    return np.nan

# ---- LOAD ----
files = glob.glob(GLOB)
print(f"Found {len(files)} main.csv files.")
if not files:
    raise FileNotFoundError(f"No CSV files at {GLOB}")

dfs = []
for f in files:
    df = pd.read_csv(f, dtype=str)  # keep raw strings
    df["__file__"] = f
    # add Participant and Trial from path
    df["Trial"] = os.path.basename(os.path.dirname(f))
    df["Participant"] = os.path.basename(os.path.dirname(os.path.dirname(f)))
    dfs.append(df)

data = pd.concat(dfs, ignore_index=True)
print(f"Combined rows: {len(data)}")

# basic checks
need = ["Lighting Condition","N-back Level","Stimulus","Participant","Trial"]
miss = [c for c in need if c not in data.columns]
if miss:
    raise ValueError(f"Missing columns: {miss}")

# ---- AUDIT RAW LABELS ----
raw_counts = (
    data["Lighting Condition"]
    .fillna("<<MISSING>>")
    .value_counts(dropna=False)
    .rename_axis("raw_label")
    .reset_index(name="rows")
)
raw_counts.to_csv(os.path.join(OUTDIR, "lighting_raw_labels_value_counts.csv"), index=False)
print("\nTop raw labels (first 20):")
print(raw_counts.head(20))

# ---- NORMALIZE ----
data["Lighting_norm"] = data["Lighting Condition"].apply(normalize_label)

map_table = (
    data.groupby(["Lighting Condition","Lighting_norm"], dropna=False)
        .size().reset_index(name="rows")
        .sort_values("rows", ascending=False)
)
map_table.to_csv(os.path.join(OUTDIR, "lighting_label_mapping.csv"), index=False)
print("\nOriginal -> Normalized mapping (top 20):")
print(map_table.head(20))

# ---- PARTICIPANT COUNTS BY LIGHTING ----
counts = (
    data.groupby(["Participant","Lighting_norm"])
        .size().unstack(fill_value=0)
        .reindex(columns=CANONICAL, fill_value=0)
)
counts.to_csv(os.path.join(OUTDIR, "lighting_counts_by_participant.csv"))

# participants with ZERO rows for Bright Light
have_bright = set(data.loc[data["Lighting_norm"]=="Bright Light (>1000 lux)","Participant"].unique())
all_parts = set(data["Participant"].unique())
missing_bright = sorted(all_parts - have_bright)

pd.DataFrame({"Participant_missing_bright": missing_bright}).to_csv(
    os.path.join(OUTDIR, "participants_missing_bright_light.csv"), index=False
)
print(f"\nParticipants missing Bright Light (>1000 lux): {len(missing_bright)}")
print(missing_bright)

# ---- COUNTS BY PARTICIPANT × N-BACK × LIGHTING (to check counterbalancing) ----
data["N-back Level"] = pd.to_numeric(data["N-back Level"], errors="coerce").astype("Int64")
counts_n = (
    data.groupby(["Participant","N-back Level","Lighting_norm"])
        .size().rename("rows").reset_index()
        .pivot_table(index=["Participant","N-back Level"], columns="Lighting_norm", values="rows", fill_value=0)
        .reindex(columns=CANONICAL, fill_value=0)
)
counts_n.to_csv(os.path.join(OUTDIR, "lighting_counts_by_participant_nback.csv"))

# ---- BRIGHT-ISH SUSPECTS THAT DIDN'T NORMALIZE ----
suspect_mask = data["Lighting_norm"].isna() & data["Lighting Condition"].astype(str).str.lower().str.contains("bright|1000|>1000|>=1000")
suspects = data.loc[suspect_mask, ["Participant","Trial","N-back Level","Lighting Condition","__file__"]].drop_duplicates()
suspects.to_csv(os.path.join(OUTDIR, "suspect_bright_variants.csv"), index=False)
print(f"\nSuspicious bright-like labels that did not normalize: {len(suspects)} rows")
print(suspects.head(10))

print("\nSaved reports in 'outputs/':")
print(" - lighting_raw_labels_value_counts.csv")
print(" - lighting_label_mapping.csv")
print(" - lighting_counts_by_participant.csv")
print(" - lighting_counts_by_participant_nback.csv")
print(" - participants_missing_bright_light.csv")
print(" - suspect_bright_variants.csv")
