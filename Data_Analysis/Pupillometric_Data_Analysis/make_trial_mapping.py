#!/usr/bin/env python3
"""
make_trial_mapping.py

Create a mapping template (Participant, Run ID, Trial, Lighting Condition, N-back Level)
from a segmented_per_trial_enriched.csv produced by compute_blink_rates_from_folder.py.
Optionally, attempt light/N-back inference from file/participant names (opt-in).

Usage:
  python make_trial_mapping.py --seg /path/to/segmented_per_trial_enriched.csv \
      --out /path/to/trial_mapping.csv

Optional (light guessing, use with caution):
  --infer-light --infer-nback
"""
import argparse, re
import pandas as pd

LIGHTING_CANON = {
    "dark": "Complete Darkness (0–5 lux)",
    "complete darkness": "Complete Darkness (0–5 lux)",
    "0-5": "Complete Darkness (0–5 lux)",
    "0–5": "Complete Darkness (0–5 lux)",
    "rather dark": "Rather Dark (10–50 lux)",
    "10-50": "Rather Dark (10–50 lux)",
    "10–50": "Rather Dark (10–50 lux)",
    "low": "Low Light (≈200 lux)",
    "200": "Low Light (≈200 lux)",
    "≈200": "Low Light (≈200 lux)",
    "rather bright": "Rather Bright (300–500 lux)",
    "300-500": "Rather Bright (300–500 lux)",
    "300–500": "Rather Bright (300–500 lux)",
    "bright": "Bright Light (>1000 lux)",
    "1000": "Bright Light (>1000 lux)",
    ">1000": "Bright Light (>1000 lux)",
}
LIGHTING_FULL = set(LIGHTING_CANON.values())

def guess_light(s: str):
    s = (s or "").lower()
    for k, v in LIGHTING_CANON.items():
        if k in s:
            return v
    return ""

def guess_nback(s: str):
    s = (s or "").lower()
    m = re.search(r'(?:(?:^|[^0-9])([123])\s*[- ]?\s*(?:back|ba)\b)|(?:n[-_ ]?back[_-]?([123]))', s)
    if m:
        nb = m.group(1) or m.group(2)
        return nb
    return ""

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", required=True, help="segmented_per_trial_enriched.csv")
    ap.add_argument("--out", required=True, help="Output mapping CSV path")
    ap.add_argument("--infer-light", action="store_true", help="Try to guess lighting from file/participant names")
    ap.add_argument("--infer-nback", action="store_true", help="Try to guess N-back from file/participant names")
    args = ap.parse_args()

    df = pd.read_csv(args.seg)
    # be lenient about column names
    cols = {c.lower(): c for c in df.columns}
    pid_col = cols.get("participant") or cols.get("participant id") or "Participant"
    run_col = cols.get("run id") or cols.get("run") or "Run ID"
    trial_col = cols.get("trial") or "Trial"
    file_col = cols.get("file") or None

    if pid_col not in df.columns or run_col not in df.columns:
        raise SystemExit(f"Expected Participant and Run ID columns. Found: {list(df.columns)}")

    base = df[[pid_col, run_col] + ([trial_col] if trial_col in df.columns else [])].drop_duplicates()
    base = base.rename(columns={pid_col:"Participant", run_col:"Run ID", trial_col:"Trial" if trial_col in df.columns else "Trial"})
    base["Lighting Condition"] = ""
    base["N-back Level"] = ""

    if args.infer_light or args.infer_nback:
        # combine strings to search
        joined = df[[pid_col, run_col] + ([trial_col] if trial_col in df.columns else [])].astype(str).agg(" ".join, axis=1)
        if file_col and file_col in df.columns:
            joined = joined + " " + df[file_col].astype(str)
        joined_map = dict(zip(df.index, joined))

    if args.infer_light:
        # weak heuristic: run-level join
        key = df[[pid_col, run_col]].astype(str).agg("|".join, axis=1)
        joined_by_key = dict(zip(key, (df[file_col] if file_col in df.columns else key)))
        guesses = []
        for _, r in base.iterrows():
            k = f"{r['Participant']}|{r['Run ID']}"
            s = joined_by_key.get(k, "")
            guesses.append(guess_light(s))
        base["Lighting Condition"] = guesses

    if args.infer_nback:
        key = df[[pid_col, run_col]].astype(str).agg("|".join, axis=1)
        joined_by_key = dict(zip(key, (df[file_col] if file_col in df.columns else key)))
        guesses = []
        for _, r in base.iterrows():
            k = f"{r['Participant']}|{r['Run ID']}"
            s = joined_by_key.get(k, "")
            guesses.append(guess_nback(s))
        base["N-back Level"] = guesses

    base = base.sort_values(["Participant","Run ID","Trial"], na_position="last")
    base.to_csv(args.out, index=False)
    print(f"Wrote mapping template: {args.out}")
    print("Fill 'Lighting Condition' with one of:")
    for v in sorted(LIGHTING_FULL):
        print(" -", v)
    print("Fill 'N-back Level' with 1, 2, or 3.")
if __name__ == "__main__":
    main()
