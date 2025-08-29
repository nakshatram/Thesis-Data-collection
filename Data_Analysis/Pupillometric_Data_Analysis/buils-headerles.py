import pandas as pd
import numpy as np
import argparse
import os
import re

# 15 condition columns in your desired order
COLS_15 = [
    "1ba_dark","2ba_dark","3ba_dark",
    "1ba_rath_da","2ba_rath_da","3ba_rath_da",
    "1ba_low_li","2ba_low_li","3ba_low_li",
    "1ba_rath_br","2ba_rath_br","3ba_rath_br",
    "1ba_bri_li","2ba_bri_li","3ba_bri_li",
]
FINAL_COLS = ["participants"] + COLS_15 + ["Individual_M", "Data_Points"]

def normalize_lighting(s: str) -> str:
    if not isinstance(s, str): return s
    t = s.strip()
    # unify dash/approx variants
    t = (t.replace("~200", "≈200")
           .replace("(0-5 lux)","(0–5 lux)")
           .replace("(10-50 lux)","(10–50 lux)")
           .replace("(300-500 lux)","(300–500 lux)"))
    if "Complete Darkness" in t: return "Complete Darkness (0–5 lux)"
    if "Rather Dark" in t:      return "Rather Dark (10–50 lux)"
    if "Low Light" in t:        return "Low Light (≈200 lux)"
    if "Rather Bright" in t:    return "Rather Bright (300–500 lux)"
    if "Bright Light" in t:     return "Bright Light (>1000 lux)"
    return t

LIGHTING_TO_CODE = {
    "Complete Darkness (0–5 lux)": "dark",
    "Rather Dark (10–50 lux)"   : "rath_da",
    "Low Light (≈200 lux)"      : "low_li",
    "Rather Bright (300–500 lux)": "rath_br",
    "Bright Light (>1000 lux)"  : "bri_li",
}

def make_key(lighting, nback):
    if pd.isna(nback): return None
    code = LIGHTING_TO_CODE.get(lighting)
    if code is None: return None
    return f"{int(nback)}ba_{code}"

def natural_p_sort(series: pd.Series) -> pd.Series:
    """Sort P1…P18 numerically, not lexicographically."""
    nums = series.str.extract(r"P(\d+)", expand=False).astype(int)
    return pd.Series(np.argsort(nums), index=series.index)

def main(seg_path, out_csv, out_xlsx, id_map_csv):
        if not os.path.exists(seg_path):
            raise FileNotFoundError(f"Cannot find {seg_path}")
        df = pd.read_csv(seg_path, low_memory=False)

        # hygiene
        df["Lighting"] = df["Lighting"].astype(str).map(normalize_lighting)
        df["Nback"] = pd.to_numeric(df["Nback"], errors="coerce").astype("Int64")
        df["pupil_mean_mm"] = pd.to_numeric(df["pupil_mean_mm"], errors="coerce")

        # Map to P1…P18
        if id_map_csv and os.path.exists(id_map_csv):
            # CSV with columns: Participant,participants (e.g., P1)
            mp = dict(pd.read_csv(id_map_csv).values)
            df["participants"] = df["Participant"].map(lambda x: mp.get(x, x))
        else:
            uniq = sorted(df["Participant"].unique())
            mp = {name: f"P{i+1}" for i, name in enumerate(uniq)}
            df["participants"] = df["Participant"].map(mp)

        # average across runs/trials for each (participant, lighting, nback)
        g = (df.groupby(["participants","Lighting","Nback"], dropna=True, observed=True)["pupil_mean_mm"]
                .mean()
                .reset_index())
        g["col"] = g.apply(lambda r: make_key(r["Lighting"], r["Nback"]), axis=1)
        g = g[~g["col"].isna()].copy()

        wide = (g.pivot_table(index="participants", columns="col", values="pupil_mean_mm", aggfunc="mean")
                  .reindex(columns=COLS_15))

        # summaries
        vals = wide.values
        wide["Individual_M"] = np.nanmean(vals, axis=1)
        wide["Data_Points"]  = np.sum(~np.isnan(vals), axis=1)

        out = wide.reset_index()
        out = out.reindex(columns=FINAL_COLS)

        # numeric sort P1…P18
        out["__order"] = out["participants"].str.extract(r"P(\d+)", expand=False).astype(int)
        out = out.sort_values("__order").drop(columns="__order")

        # round like your sheet
        for c in COLS_15 + ["Individual_M"]:
            out[c] = out[c].round(2)

        # write files
        out_csv  = out_csv  or "participant_matrix_15conds.csv"
        out_xlsx = out_xlsx or "participant_matrix_15conds.xlsx"
        out.to_csv(out_csv, index=False)
        with pd.ExcelWriter(out_xlsx) as xl:
            out.to_excel(xl, index=False, sheet_name="matrix")

        print(f"Saved {out_csv} and {out_xlsx} (rows={out.shape[0]}, cols={out.shape[1]})")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", default="segmented_per_trial.csv")
    ap.add_argument("--out-csv", default="participant_matrix_15conds.csv")
    ap.add_argument("--out-xlsx", default="participant_matrix_15conds.xlsx")  # Excel output
    ap.add_argument("--id-map", default="", help="optional CSV: Participant,participants")
    args = ap.parse_args()
    main(args.seg, args.out_csv, args.out_xlsx, args.id_map)
