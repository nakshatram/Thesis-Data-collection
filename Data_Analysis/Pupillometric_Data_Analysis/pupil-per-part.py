import os, re
import numpy as np
import pandas as pd

ROOT = "/Users/snakshatram/Downloads/Thesis/Thesis-Data-collection/participants_data"
OUT  = "segmented_per_trial.csv"

# Trial → lighting mapping
LIGHTING_MAP = {
    "trial_1": "Low Light (≈200 lux)",
    "trial_2": "Rather Dark (10–50 lux)",
    "trial_3": "Complete Darkness (0–5 lux)",
    "trial_4": "Rather Bright (300–500 lux)",
    "trial_5": "Bright Light (>1000 lux)",
}

# filenames we’ll try inside each trial folder
CAND_FILENAMES = ["eye_data_clean.csv", "clean_eye_data.csv", "eye_data.csv", "clean_eye.csv"]

def find_csv(trial_dir):
    for nm in CAND_FILENAMES:
        p = os.path.join(trial_dir, nm)
        if os.path.exists(p):
            return p
    for f in os.listdir(trial_dir):
        if f.lower().endswith(".csv"):
            return os.path.join(trial_dir, f)
    return None

def read_eye_csv(path):
    """
    Read eye CSV that may be headerless (as in your sample) or have headers.
    Expected columns in headerless case:
      0: Participant
      1: Run
      2: timestamp (likely ms)
      3: left pupil mm
      4: right pupil mm
      5: blink (0/1)
    """
    try:
        df_try = pd.read_csv(path, nrows=1, header=None)
        # If the first row looks like strings for Participant/Run, assume headerless
        # (e.g., "Hari_1","Run1",<big number>,...)
        looks_headerless = isinstance(df_try.iloc[0,0], str) and isinstance(df_try.iloc[0,1], str)
        if looks_headerless:
            df = pd.read_csv(path, header=None, names=[
                "Participant","Run","timestamp","pupil_left_mm","pupil_right_mm","blink"
            ])
        else:
            # has headers already
            df = pd.read_csv(path)
            # try to map column names to our standard ones
            cols = {c.lower(): c for c in df.columns}
            def pick(*cands):
                for c in cands:
                    if c in cols: return cols[c]
                return None
            # rename if needed
            rename = {}
            if "participant" in cols: rename[cols["participant"]] = "Participant"
            if "run" in cols: rename[cols["run"]] = "Run"
            ts = pick("timestamp","time","time_s","t")
            if ts: rename[ts] = "timestamp"
            l  = pick("pupil_left_mm","pupil_diameter_left","pupil_l","left_pupil","left")
            r  = pick("pupil_right_mm","pupil_diameter_right","pupil_r","right_pupil","right")
            bl = pick("blink","is_blink","blink_detected")
            df = df.rename(columns=rename)
            if "pupil_left_mm" not in df.columns and l: df = df.rename(columns={l:"pupil_left_mm"})
            if "pupil_right_mm" not in df.columns and r: df = df.rename(columns={r:"pupil_right_mm"})
            if "blink" not in df.columns and bl: df = df.rename(columns={bl:"blink"})
    except Exception:
        # fall back: assume headerless
        df = pd.read_csv(path, header=None, names=[
            "Participant","Run","timestamp","pupil_left_mm","pupil_right_mm","blink"
        ])
    return df

def normalize_time_seconds(ts):
    ts = pd.to_numeric(ts, errors="coerce")
    # Heuristic: if values are large (~1e8–1e12), treat as milliseconds
    span = ts.max() - ts.min()
    if span > 1e6:  # likely ms
        ts_s = (ts - ts.min()) / 1000.0
    else:
        # already seconds (or small span) — shift to start at 0
        ts_s = ts - ts.min()
    ts_s = ts_s.fillna(0.0)
    return ts_s

def infer_nback_by_time_thirds(t_seconds):
    """
    Split a trial by equal-time thirds -> labels 1,2,3.
    """
    if len(t_seconds) == 0:
        return pd.Series([], dtype=int)
    total = float(t_seconds.max() - t_seconds.min())
    if total <= 0:
        # split by index thirds
        n = len(t_seconds)
        idx = np.arange(n)
        edges = [0, n/3, 2*n/3, n]
        nb = np.empty(n, dtype=int)
        nb[idx <  edges[1]] = 1
        nb[(idx >= edges[1]) & (idx < edges[2])] = 2
        nb[idx >= edges[2]] = 3
        return pd.Series(nb, index=t_seconds.index)
    e1, e2 = total/3.0, 2.0*total/3.0
    t0 = t_seconds.min()
    rel = t_seconds - t0
    nb = np.where(rel <= e1, 1, np.where(rel <= e2, 2, 3))
    return pd.Series(nb, index=t_seconds.index)

def summarize_block(participant, run_name, trial_name, lighting, n, sub, t_sub):
    seg_dur = float(t_sub.max() - t_sub.min()) if len(t_sub) > 1 else 0.0
    samples = int(len(sub))
    # Blink handling (blink may be float like 0.0/1.0)
    if "blink" in sub.columns:
        blink_count = int(pd.to_numeric(sub["blink"], errors="coerce").fillna(0).round().sum())
    else:
        blink_count = 0
    blink_rate_min = (blink_count / seg_dur) * 60.0 if seg_dur > 0 else np.nan
    mean_mm = float(pd.to_numeric(sub["pupil_mean_mm"], errors="coerce").mean()) if samples else np.nan
    sd_mm   = float(pd.to_numeric(sub["pupil_mean_mm"], errors="coerce").std(ddof=1)) if samples > 1 else np.nan

    return {
        "Participant": participant,
        "Run": run_name,
        "Trial": trial_name,
        "Lighting": lighting,
        "Nback": int(n),
        "pupil_mean_mm": mean_mm,
        "pupil_sd_mm": sd_mm,
        "blink_rate_min": float(blink_rate_min) if not np.isnan(blink_rate_min) else np.nan,
        "blink_count": blink_count,
        "seg_duration_s": seg_dur,
        "duration_s": seg_dur,   # if you later want "effective duration", change here
        "samples": samples,
    }

def process_trial(participant, trial_dir, trial_name):
    path = find_csv(trial_dir)
    if not path:
        print(f"[WARN] No CSV in {participant}/{trial_name}")
        return pd.DataFrame()

    df = read_eye_csv(path)

    # Basic coercions
    for c in ["pupil_left_mm","pupil_right_mm","blink","timestamp"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Make pupil_mean_mm from binocular
    if {"pupil_left_mm","pupil_right_mm"} <= set(df.columns):
        df["pupil_mean_mm"] = df[["pupil_left_mm","pupil_right_mm"]].mean(axis=1)
    else:
        # If only a single pupil column exists, try to find it
        pup_single = None
        for c in df.columns:
            if c.lower().startswith("pupil") and c not in {"pupil_left_mm","pupil_right_mm"}:
                pup_single = c; break
        if pup_single is None:
            print(f"[ERROR] {participant}/{trial_name}: no pupil columns found.")
            return pd.DataFrame()
        df["pupil_mean_mm"] = pd.to_numeric(df[pup_single], errors="coerce")

    # Time (seconds from trial start)
    if "timestamp" in df.columns:
        t_sec = normalize_time_seconds(df["timestamp"])
    else:
        # fallback: assume ~60Hz
        t_sec = pd.Series(np.arange(len(df))/60.0, index=df.index)

    # Nback (infer by time thirds)
    nback = infer_nback_by_time_thirds(t_sec)
    df = df.assign(Nback=nback)

    # Run name
    if "Run" in df.columns and df["Run"].astype(str).str.startswith("Run").any():
        run_name = df["Run"].astype(str).iloc[0]
    else:
        # derive from trial name
        digits = "".join(ch for ch in trial_name if ch.isdigit())
        run_name = f"Run{digits}" if digits else "Run?"

    lighting = LIGHTING_MAP.get(trial_name, "Unknown")

    out = []
    for n in [1,2,3]:
        sub = df[df["Nback"] == n]
        if sub.empty:
            # still write a row for completeness
            out.append({
                "Participant": participant, "Run": run_name, "Trial": trial_name,
                "Lighting": lighting, "Nback": n, "pupil_mean_mm": np.nan, "pupil_sd_mm": np.nan,
                "blink_rate_min": np.nan, "blink_count": 0, "seg_duration_s": 0.0,
                "duration_s": 0.0, "samples": 0
            })
        else:
            t_sub = t_sec.loc[sub.index]
            out.append(summarize_block(participant, run_name, trial_name, lighting, n, sub, t_sub))
    return pd.DataFrame(out)

def main():
    all_rows = []
    for participant in sorted(os.listdir(ROOT)):
        pdir = os.path.join(ROOT, participant)
        if not os.path.isdir(pdir): continue
        for trial_name in sorted(os.listdir(pdir)):
            tdir = os.path.join(pdir, trial_name)
            if not os.path.isdir(tdir): continue
            try:
                df_trial = process_trial(participant, tdir, trial_name)
                if not df_trial.empty:
                    all_rows.append(df_trial)
                else:
                    print(f"[WARN] Empty: {participant}/{trial_name}")
            except Exception as e:
                print(f"[ERROR] {participant}/{trial_name}: {e}")

    out = pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()
    out.to_csv(OUT, index=False)
    print(f"Saved {OUT} with shape {out.shape}")

if __name__ == "__main__":
    main()
