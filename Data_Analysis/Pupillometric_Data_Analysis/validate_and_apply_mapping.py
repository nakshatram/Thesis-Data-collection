#!/usr/bin/env python3
"""
validate_and_apply_mapping.py

Validate a trial mapping file and merge it into segmented_per_trial_enriched.csv.
Writes segmented_per_trial_enriched_mapped.csv
"""
import argparse, sys
import pandas as pd

LIGHTING_ALLOWED = [
    "Complete Darkness (0–5 lux)",
    "Rather Dark (10–50 lux)",
    "Low Light (≈200 lux)",
    "Rather Bright (300–500 lux)",
    "Bright Light (>1000 lux)",
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", required=True, help="segmented_per_trial_enriched.csv")
    ap.add_argument("--map", required=True, help="trial_mapping.csv produced and filled by make_trial_mapping.py")
    ap.add_argument("--out", required=True, help="Output: segmented_per_trial_enriched_mapped.csv")
    args = ap.parse_args()

    seg = pd.read_csv(args.seg)
    mp = pd.read_csv(args.map)

    # Normalize column names
    def pick(df, cands):
        for c in cands:
            if c in df.columns: return c
        return None

    pid_s = pick(seg, ["Participant","Participant ID"])
    run_s = pick(seg, ["Run ID","Run"])
    trial_s = pick(seg, ["Trial"])

    pid_m = pick(mp, ["Participant","Participant ID"])
    run_m = pick(mp, ["Run ID","Run"])
    trial_m = pick(mp, ["Trial"])
    light_m = pick(mp, ["Lighting Condition","Lighting"])
    nback_m = pick(mp, ["N-back Level","Nback","level"])

    for need, got in [("Participant", pid_m), ("Run ID", run_m), ("Lighting Condition", light_m), ("N-back Level", nback_m)]:
        if not got:
            sys.exit(f"Mapping file missing {need} column. Found: {list(mp.columns)}")

    # Validate allowed values
    bad_light = mp[~mp[light_m].isin(LIGHTING_ALLOWED) & mp[light_m].notna() & (mp[light_m].astype(str)!="")]
    if len(bad_light):
        print("[ERROR] Found lighting labels not in allowed list:")
        print(bad_light[[pid_m, run_m, light_m]].to_string(index=False))
        sys.exit(2)

    bad_nb = mp[~mp[nback_m].astype(str).isin(["1","2","3"])]
    if len(bad_nb):
        print("[ERROR] N-back must be 1/2/3. Offenders:")
        print(bad_nb[[pid_m, run_m, nback_m]].to_string(index=False))
        sys.exit(2)

    # Duplicates
    dups = mp.duplicated(subset=[pid_m, run_m], keep=False)
    if dups.any():
        print("[ERROR] Duplicated Participant × Run ID in mapping:")
        print(mp.loc[dups, [pid_m, run_m]].to_string(index=False))
        sys.exit(2)

    merged = seg.merge(mp.rename(columns={pid_m:"Participant", run_m:"Run ID", trial_m:"Trial", light_m:"Lighting Condition", nback_m:"N-back Level"}),
                       on=["Participant","Run ID","Trial"], how="left")

    missing = merged["Lighting Condition"].isna() | merged["N-back Level"].isna()
    if missing.any():
        print("[WARN] Some rows have missing mapping; check these Participant/Run/Trial combos:")
        print(merged.loc[missing, ["Participant","Run ID","Trial"]].drop_duplicates().to_string(index=False))

    merged.to_csv(args.out, index=False)
    print(f"[OK] Wrote: {args.out}")
    # Coverage report
    cov = (merged.dropna(subset=["Lighting Condition","N-back Level"])
                .groupby(["Participant","Lighting Condition","N-back Level"]).size().reset_index(name="n_trials"))
    print("\nCoverage (per Participant × Lighting × N-back):")
    print(cov.to_string(index=False))

if __name__ == "__main__":
    main()
