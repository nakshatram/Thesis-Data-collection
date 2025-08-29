# blink_rate_mean_sd.py
# Mean ± SD blink rate by Lighting × N-back (group bars, no point overlays).
#
# Works with either:
#   A) segmented_per_trial_enriched.csv  (block-level; has seg_duration_s)
#   B) blink_participant_by_lighting_nback_clean.csv (participant-level)
#
# Run examples:
#   python blink_rate_mean_sd.py --in outputs_eye/segmented_per_trial_enriched.csv
#   python blink_rate_mean_sd.py --in outputs_eye/blink_participant_by_lighting_nback_clean.csv
#
# Optional filters (only applied if block-level file is used):
#   --min-dur 60 --min-rate 0 --max-rate 120
#
# Outputs -> outputs_eye/:
#   - blink_participant_by_lighting_nback_clean.csv   (if rebuilt from blocks)
#   - blink_summary_by_lighting_nback_mean_sd.csv
#   - blink_mean_pivot.csv
#   - blink_mean_sd_pivot.csv
#   - table_blink_rate_by_lighting_nback.tex
#   - blink_rate_by_lighting_nback_mean_sd.png
#   - blink_coverage_counts_by_lighting_nback.csv

import os, argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ---------- Style ----------
sns.set_theme(style="white")
plt.rcParams.update({
    "axes.facecolor":"white",
    "figure.facecolor":"white",
    "axes.grid":False,
    "patch.edgecolor":"none",
    "patch.linewidth":0.0
})
PALETTE   = {1:"#E8D4D1", 2:"#A06F8C", 3:"#808080"}
HUE_ORDER = [1,2,3]
LIGHTING_ORDER = [
    "Complete Darkness (0–5 lux)",
    "Rather Dark (10–50 lux)",
    "Low Light (≈200 lux)",
    "Rather Bright (300–500 lux)",
    "Bright Light (>1000 lux)",
]

def _finish(ax, ylabel="Blink rate"):
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Lighting Condition")
    for s in ("left","bottom","right","top"):
        ax.spines[s].set_visible(True)
        ax.spines[s].set_color("#000")
        ax.spines[s].set_linewidth(0.8)
    plt.xticks(rotation=20)
    leg = ax.legend(title="N-back Level", loc="center left",
                    bbox_to_anchor=(1.02,0.5), frameon=False, borderaxespad=0.0)
    if leg:
        for h in getattr(leg, "legend_handles", []):
            try: h.set_edgecolor("none")
            except: pass

def _canon_cols(df):
    # Accept Lighting or Lighting Condition; Nback or N-back Level; Participant or Participant ID
    df = df.copy()
    if "Lighting Condition" not in df.columns and "Lighting" in df.columns:
        df.rename(columns={"Lighting":"Lighting Condition"}, inplace=True)
    if "N-back Level" not in df.columns and "Nback" in df.columns:
        df.rename(columns={"Nback":"N-back Level"}, inplace=True)
    if "Participant" not in df.columns and "Participant ID" in df.columns:
        df.rename(columns={"Participant ID":"Participant"}, inplace=True)
    return df

def _order_cats(df):
    df = df.copy()
    df["Lighting Condition"] = pd.Categorical(df["Lighting Condition"],
                                              categories=LIGHTING_ORDER, ordered=True)
    df["N-back Level"] = pd.Categorical(pd.to_numeric(df["N-back Level"], errors="coerce"),
                                        categories=[1,2,3], ordered=True)
    return df

def _build_participant_means_from_blocks(blocks, min_dur, min_rate, max_rate):
    # Expect columns: Participant, Lighting Condition, N-back Level, seg_duration_s, blink_rate_min
    need = {"Participant","Lighting Condition","N-back Level","blink_rate_min"}
    missing = [c for c in need if c not in blocks.columns]
    if missing:
        raise ValueError(f"Input is block-level but missing columns: {missing}")

    # Optional duration filter only if seg_duration_s exists
    if "seg_duration_s" in blocks.columns:
        before = len(blocks)
        if min_dur is not None:
            blocks = blocks[blocks["seg_duration_s"] >= float(min_dur)]
        # keep informative print
        print(f"Duration filter kept {len(blocks)}/{before} blocks (>= {min_dur}s).")
    else:
        print("No 'seg_duration_s' column found; skipping duration filter.")

    # Rate range filter
    before = len(blocks)
    lo = -np.inf if min_rate is None else float(min_rate)
    hi =  np.inf if max_rate is None else float(max_rate)
    blocks = blocks[pd.to_numeric(blocks["blink_rate_min"], errors="coerce").between(lo, hi)]
    print(f"Rate range filter kept {len(blocks)}/{before} blocks ([{lo}, {hi}]).")

    # Drop rows with missing labeling
    blocks = blocks.dropna(subset=["Participant","Lighting Condition","N-back Level","blink_rate_min"])
    blocks = _order_cats(_canon_cols(blocks))
    blocks = blocks.dropna(subset=["Lighting Condition","N-back Level"])

    if blocks.empty:
        raise RuntimeError("No blocks left after filtering — relax thresholds or check the input file.")

    # Participant means per cell
    part = (blocks.groupby(["Participant","Lighting Condition","N-back Level"], observed=True, as_index=False)
                  .agg(blink_rate_min=("blink_rate_min","mean"),
                       trials_contributed=("blink_rate_min","size")))
    return part

def _ensure_participant_level(df):
    """Return df guaranteed to be Participant × Lighting × N-back with 'blink_rate_min'."""
    df = _canon_cols(df)
    if "blink_rate_min" not in df.columns:
        raise ValueError("Input file must contain 'blink_rate_min'.")

    is_block_level = "seg_duration_s" in df.columns or "Run" in df.columns or "Trial" in df.columns
    return is_block_level

def main(in_csv, min_dur, min_rate, max_rate):
    outdir = "outputs_eye"
    os.makedirs(outdir, exist_ok=True)

    df = pd.read_csv(in_csv)
    is_block_level = _ensure_participant_level(df)

    if is_block_level:
        # Build participant-level means from blocks (with filters)
        part = _build_participant_means_from_blocks(df, min_dur, min_rate, max_rate)
        part_out = os.path.join(outdir, "blink_participant_by_lighting_nback_clean.csv")
        part.to_csv(part_out, index=False)
        print(f"Wrote participant means: {part_out}")
    else:
        # Already participant-level
        part = _order_cats(_canon_cols(df))
        # If user passed filters, apply to the participant means too
        lo = -np.inf if min_rate is None else float(min_rate)
        hi =  np.inf if max_rate is None else float(max_rate)
        before = len(part)
        part = part[pd.to_numeric(part["blink_rate_min"], errors="coerce").between(lo, hi)]
        print(f"Participant rows kept after rate filter [{lo}, {hi}]: {len(part)}/{before}")

    # Coverage table
    cov = (part.groupby(["Lighting Condition","N-back Level"]).size()
                .unstack(fill_value=0)
                .reindex(LIGHTING_ORDER))
    cov.to_csv(os.path.join(outdir,"blink_coverage_counts_by_lighting_nback.csv"))

    # Group mean ± SD across participants
    grp = (part.groupby(["Lighting Condition","N-back Level"], observed=True, as_index=False)
                .agg(mean_rate=("blink_rate_min","mean"),
                     sd_rate=("blink_rate_min","std"),
                     n=("blink_rate_min","count")))
    grp.to_csv(os.path.join(outdir,"blink_summary_by_lighting_nback_mean_sd.csv"), index=False)

    # Pivot helpers for Overleaf or quick checks
    grp.pivot(index="N-back Level", columns="Lighting Condition", values="mean_rate") \
       .to_csv(os.path.join(outdir,"blink_mean_pivot.csv"))
    grp.pivot(index="N-back Level", columns="Lighting Condition", values="sd_rate") \
       .to_csv(os.path.join(outdir,"blink_mean_sd_pivot.csv"))

    # Overleaf table
    lines = []
    lines.append(r"\begin{table}[h]")
    lines.append(r"  \centering")
    lines.append(r"  \caption{Mean blink rate  and SD across lighting conditions and N-back levels }")
    lines.append(r"  \label{tab:blink_rate}")
    lines.append(r"  \begin{tabular}{lccc}")
    lines.append(r"    \toprule")
    lines.append(r"    \textbf{Lighting condition} & \textbf{1-back} & \textbf{2-back} & \textbf{3-back} \\")
    lines.append(r"    \midrule")
    for lc in LIGHTING_ORDER:
        row = [lc.replace("%", r"\%")]
        for nb in [1,2,3]:
            sub = grp[(grp["Lighting Condition"]==lc) & (grp["N-back Level"]==nb)]
            if sub.empty:
                row.append("--")
            else:
                row.append(f"{sub['mean_rate'].iloc[0]:.1f} ({sub['sd_rate'].iloc[0]:.1f})")
        lines.append(f"    {row[0]} & {row[1]} & {row[2]} & {row[3]} \\\\")
    lines.append(r"    \bottomrule")
    lines.append(r"  \end{tabular}")
    lines.append(r"\end{table}")
    with open(os.path.join(outdir,"table_blink_rate_by_lighting_nback.tex"),"w") as f:
        f.write("\n".join(lines))

    # Plot (Mean ± SD), no numbers, no points
    plt.figure(figsize=(10,6))
    ax = sns.barplot(
        data=part, x="Lighting Condition", y="blink_rate_min",
        hue="N-back Level", hue_order=HUE_ORDER, order=LIGHTING_ORDER,
        estimator=np.mean, errorbar="sd",
        palette=PALETTE, saturation=1.0, linewidth=0
    )
    _finish(ax, ylabel="Blink rate ")
    plt.tight_layout()
    out_png = os.path.join(outdir,"blink_rate_by_lighting_nback_mean_sd.png")
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Wrote: {out_png}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_csv", required=True,
                    help="Path to segmented_per_trial_enriched.csv OR blink_participant_by_lighting_nback_clean.csv")
    ap.add_argument("--min-dur", type=float, default=60.0,
                    help="Min block duration in seconds (only if block-level file; default=60)")
    ap.add_argument("--min-rate", type=float, default=0.0,
                    help="Min blink rate to keep (default=0)")
    ap.add_argument("--max-rate", type=float, default=120.0,
                    help="Max blink rate to keep (default=120)")
    args = ap.parse_args()
    main(args.in_csv, args.min_dur, args.min_rate, args.max_rate)
