# rebuild_participant_csv.py
# Recreate outputs_eye/participant_by_lighting_nback.csv from segmented blocks.
# Works with or without QC filtering so old scripts (like pupil-data-suspect.py) run again.

import os, argparse
import pandas as pd
import numpy as np

LIGHTING_ORDER = [
    "Complete Darkness (0–5 lux)",
    "Rather Dark (10–50 lux)",
    "Low Light (≈200 lux)",
    "Rather Bright (300–500 lux)",
    "Bright Light (>1000 lux)",
]

def _coerce(x): return pd.to_numeric(x, errors="coerce")

def load_segmented(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {path}.")
    seg = pd.read_csv(path)

    # Normalize column names if needed
    rename = {}
    if "Lighting Condition" in seg.columns: rename["Lighting Condition"] = "Lighting"
    if "N-back Level" in seg.columns:       rename["N-back Level"]       = "Nback"
    if "mean_bino" in seg.columns and "pupil_mean_mm" not in seg.columns:
        rename["mean_bino"] = "pupil_mean_mm"
    seg = seg.rename(columns=rename)

    # Check basics
    needed = {"Participant","Lighting","Nback","pupil_mean_mm"}
    miss = needed - set(seg.columns)
    if miss:
        raise ValueError(f"{path} missing columns: {sorted(miss)}")

    # Coerce types
    seg["Lighting"] = pd.Categorical(seg["Lighting"], categories=LIGHTING_ORDER, ordered=True)
    seg["Nback"] = pd.Categorical(_coerce(seg["Nback"]), categories=[1,2,3], ordered=True)
    seg["pupil_mean_mm"] = _coerce(seg["pupil_mean_mm"])

    # Optional fields for QC
    if "duration_s" in seg.columns: seg["duration_s"] = _coerce(seg["duration_s"])
    if "samples"    in seg.columns: seg["samples"]    = _coerce(seg["samples"])
    return seg

def apply_qc(seg, min_mm, max_mm, min_dur, min_samples):
    pupil_ok   = seg["pupil_mean_mm"].between(min_mm, max_mm)
    dur_ok     = (("duration_s" not in seg.columns) | seg["duration_s"].isna()
                  | (seg["duration_s"] >= float(min_dur)))
    samples_ok = (("samples" not in seg.columns) | seg["samples"].isna()
                  | (seg["samples"] >= int(min_samples)))
    return seg[pupil_ok & dur_ok & samples_ok].copy()

def main(seg_path, apply_qc_flag, min_mm, max_mm, min_dur, min_samples):
    outdir = "outputs_eye"
    os.makedirs(outdir, exist_ok=True)

    seg = load_segmented(seg_path)
    if apply_qc_flag:
        seg = apply_qc(seg, min_mm, max_mm, min_dur, min_samples)

    # Participant-level means per Lighting × Nback (like before)
    part = (seg.groupby(["Participant","Lighting","Nback"], observed=True, as_index=False)
              .agg(pupil_mean_mm=("pupil_mean_mm","mean"),
                   trials_contributed=("pupil_mean_mm","size")))
    part["Nback_str"] = part["Nback"].astype(int).astype(str)

    out_path = os.path.join(outdir, "participant_by_lighting_nback.csv")
    part.to_csv(out_path, index=False)
    print(f"Wrote: {out_path}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", default="outputs_eye/segmented_per_trial.csv",
                    help="Path to segmented_per_trial.csv")
    ap.add_argument("--apply-qc", action="store_true",
                    help="Apply QC filters (min/max pupil, min duration, min samples)")
    ap.add_argument("--min-mm", type=float, default=1.0)
    ap.add_argument("--max-mm", type=float, default=8.0)
    ap.add_argument("--min-dur", type=float, default=60.0)
    ap.add_argument("--min-samples", type=int, default=1000)
    args = ap.parse_args()
    main(args.seg, args.apply_qc, args.min_mm, args.max_mm, args.min_dur, args.min_samples)
