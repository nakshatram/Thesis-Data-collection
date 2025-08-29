#!/usr/bin/env python3
"""
compute_blink_rates_from_folder.py

Scan a participants_data directory that contains participant subfolders with trial_X subfolders,
each holding an eye_data_clean.csv file (sample-level with Blink flags and Timestamp).

Outputs:
- segmented_per_trial_enriched.csv  (per Participant × Run ID/Trial row with blink_count, duration, blink_rate_min)
- (optional) If --map is supplied, will left-join Lighting Condition and N-back Level, and write
  segmented_per_trial_enriched_mapped.csv to use with downstream scripts.
"""

import os, argparse, re
from pathlib import Path
import numpy as np
import pandas as pd

def infer_dt_seconds(ts_series: pd.Series):
    ts = pd.to_numeric(ts_series, errors="coerce").dropna().values
    diffs = np.diff(ts)
    diffs = diffs[diffs > 0]
    if len(diffs) == 0:
        return None, None
    med = float(np.median(diffs))
    if med >= 1000 and med < 1e6:
        unit = "us"
        dt = med / 1e6
    elif med >= 5 and med < 1000:
        unit = "ms"
        dt = med / 1000.0
    else:
        unit = "s"
        dt = med
    return dt, unit

def count_blinks(mask, dt, min_blink_s=0.1, max_blink_s=0.8):
    count = 0
    i = 0
    n = len(mask)
    while i < n:
        if mask[i]:
            j = i + 1
            while j < n and mask[j]:
                j += 1
            dur = (j - i) * dt
            if (dur >= min_blink_s) and (dur <= max_blink_s):
                count += 1
            i = j
        else:
            i += 1
    return count

def find_files(root: Path, filename="eye_data_clean.csv"):
    return list(root.rglob(filename))

def extract_trial_from_path(path: Path):
    # e.g., .../trial_1/eye_data_clean.csv -> trial_1
    for part in path.parts[::-1]:
        m = re.match(r"trial[_\- ]?(\d+)", part, re.IGNORECASE)
        if m:
            return f"trial_{m.group(1)}"
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Path to participants_data folder")
    ap.add_argument("--pattern", default="eye_data_clean.csv", help="File name to search for (default: eye_data_clean.csv)")
    ap.add_argument("--outdir", default="outputs_eye", help="Directory to write outputs (default: outputs_eye)")
    ap.add_argument("--map", dest="map_csv", default=None,
                    help="Optional mapping CSV with columns: Participant or Participant ID, Run ID or Trial, Lighting Condition, N-back Level")
    args = ap.parse_args()

    root = Path(args.root).expanduser()
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

    files = find_files(root, args.pattern)
    if not files:
        raise SystemExit(f"No files named '{args.pattern}' found under {root}")

    rows = []
    for f in sorted(files):
        try:
            df = pd.read_csv(f)
        except Exception as e:
            print(f"[warn] Could not read {f}: {e}")
            continue

        # Column names expected in sample: Participant ID, Run ID, Timestamp, Blink
        # Be lenient with names
        cols = {c.lower(): c for c in df.columns}
        pid_col = cols.get("participant id") or cols.get("participant") or list(df.columns)[0]
        run_col = cols.get("run id") or cols.get("run") or cols.get("trial") or None
        ts_col  = cols.get("timestamp") or cols.get("time_s") or cols.get("timestamp_ms") or None
        blink_col = cols.get("blink") or cols.get("blink_flag") or None

        if blink_col is None or ts_col is None:
            print(f"[warn] Missing required columns in {f.name}: have {list(df.columns)}")
            continue

        # Compute per file (or per Run if multiple) — safer to group by Run ID if present
        if run_col and run_col in df.columns:
            groups = df.groupby([pid_col, run_col])
        else:
            # fall back to file-level; derive run from path (trial_#)
            trial_from_path = extract_trial_from_path(f)
            pid_in_file = str(df[pid_col].iloc[0]) if pid_col in df.columns else f.parent.parent.name
            run_id = trial_from_path or "Run1"
            df = df.copy()
            df["__pid__"] = pid_in_file
            df["__run__"] = run_id
            groups = df.groupby(["__pid__", "__run__"])

        for (pid, run), g in groups:
            dt, unit = infer_dt_seconds(g[ts_col])
            ts = pd.to_numeric(g[ts_col], errors="coerce").values.astype(float)
            # normalize to seconds
            if unit == "us":
                ts_sec = ts / 1e6
            elif unit == "ms":
                ts_sec = ts / 1000.0
            else:
                ts_sec = ts
            duration_s = float(np.nanmax(ts_sec) - np.nanmin(ts_sec)) if np.isfinite(ts_sec).any() else (len(g) * (dt or 0))
            mask = (pd.to_numeric(g[blink_col], errors="coerce") > 0).fillna(False).values
            blink_count = count_blinks(mask, dt if dt else 1/60.0)
            blink_rate_min = blink_count / (duration_s / 60.0) if duration_s > 0 else np.nan

            rows.append({
                "Participant": pid,
                "Run ID": run,
                "Trial": extract_trial_from_path(f),
                "file": str(f),
                "seg_duration_s": round(duration_s, 3),
                "blink_count": int(blink_count),
                "blink_rate_min": float(blink_rate_min),
                "dt_est_s": dt,
                "timestamp_unit": unit
            })

    trial_df = pd.DataFrame(rows).sort_values(["Participant","Run ID","Trial"]).reset_index(drop=True)
    out_csv = outdir / "/Users/snakshatram/Downloads/Thesis/Thesis-Data-collection/outputs_eye/new_segmented_per_trial_enriched.csv"
    trial_df.to_csv(out_csv, index=False)
    print(f"Wrote per-trial blink metrics: {out_csv}  (rows={len(trial_df)})")

    # Optional mapping join
    if args.map_csv:
        map_df = pd.read_csv(args.map_csv)
        # Canonicalize column names for join
        def pick(d, cands):
            for c in cands:
                if c in d.columns: return c
            return None

        pid_m = pick(map_df, ["Participant","Participant ID"])
        run_m = pick(map_df, ["Run ID","Run","Trial","trial"])
        light_m = pick(map_df, ["Lighting Condition","Lighting"])
        nback_m = pick(map_df, ["N-back Level","Nback","level"])

        if not all([pid_m, run_m, light_m, nback_m]):
            print("[warn] Mapping CSV missing expected columns; skipping join.")
        else:
            m = map_df.rename(columns={pid_m:"Participant", run_m:"Run ID", light_m:"Lighting Condition", nback_m:"N-back Level"})
            merged = trial_df.merge(m, on=["Participant","Run ID"], how="left")
            mapped_csv = outdir / "segmented_per_trial_enriched_mapped.csv"
            merged.to_csv(mapped_csv, index=False)
            print(f"Wrote mapped file (for 15-condition aggregation): {mapped_csv}")

if __name__ == "__main__":
    main()
