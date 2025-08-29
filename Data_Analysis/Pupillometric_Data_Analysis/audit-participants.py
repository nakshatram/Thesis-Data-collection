# audit_participants.py
import os, pandas as pd

ROOT = "/Users/snakshatram/Downloads/Thesis/Thesis-Data-collection/participants_data"
CAND_FILENAMES = ["clean_eye_data.csv", "eye_data_clean.csv", "eye_data.csv", "clean_eye.csv"]

def find_csv(trial_dir):
    for name in CAND_FILENAMES:
        p = os.path.join(trial_dir, name)
        if os.path.exists(p):
            return p
    # fallback: any .csv inside the trial folder
    for f in os.listdir(trial_dir):
        if f.lower().endswith(".csv"):
            return os.path.join(trial_dir, f)
    return None

def audit():
    problems = []
    ok = []
    for participant in sorted(os.listdir(ROOT)):
        pdir = os.path.join(ROOT, participant)
        if not os.path.isdir(pdir): continue

        for trial in sorted(os.listdir(pdir)):
            tdir = os.path.join(pdir, trial)
            if not os.path.isdir(tdir): continue

            csv_path = find_csv(tdir)
            if not csv_path:
                problems.append((participant, trial, "NO_CSV"))
                continue

            try:
                df = pd.read_csv(csv_path, nrows=5, low_memory=False)
            except Exception as e:
                problems.append((participant, trial, f"READ_FAIL: {e}"))
                continue

            cols = set(c.lower() for c in df.columns)
            has_time = any(c in cols for c in ["time", "time_s", "timestamp", "t"])
            has_pupil = any(c in cols for c in ["pupil_diameter", "pupil_diameter_left", "pupil_diameter_right", "pupil_mm", "pupil", "pupil_l", "pupil_r"])
            has_blink = any(c in cols for c in ["blink", "is_blink", "blink_detected"])
            has_nback = any(c in cols for c in ["nback", "n_back", "level", "task", "block", "block_label"])

            ok.append((participant, trial, os.path.basename(csv_path), has_time, has_pupil, has_blink, has_nback, list(df.columns)))

    # Print concise report
    print("\n=== OK (first rows show booleans for key column families) ===")
    for r in ok:
        participant, trial, fname, has_time, has_pupil, has_blink, has_nback, cols = r
        print(f"{participant}/{trial} -> {fname} | time:{has_time} pupil:{has_pupil} blink:{has_blink} nback:{has_nback}")

    print("\n=== Problems ===")
    for r in problems:
        print(r)

if __name__ == "__main__":
    audit()
