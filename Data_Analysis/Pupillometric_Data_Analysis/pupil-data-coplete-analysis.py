import os, argparse, numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns

# ---------- Style ----------
sns.set_theme(style="white")
plt.rcParams.update({"axes.facecolor":"white","figure.facecolor":"white","axes.grid":False,
                     "patch.edgecolor":"none","patch.linewidth":0.0})
PALETTE={1:"#E8D4D1",2:"#A06F8C",3:"#808080"}; HUE_ORDER=[1,2,3]
LIGHTING_ORDER=[
    "Complete Darkness (0–5 lux)","Rather Dark (10–50 lux)","Low Light (≈200 lux)",
    "Rather Bright (300–500 lux)","Bright Light (>1000 lux)",
]

def _full_border(ax):
    for s in ("left","bottom","right","top"):
        ax.spines[s].set_visible(True); ax.spines[s].set_color("#000"); ax.spines[s].set_linewidth(0.8)
def _finish(ax): _full_border(ax); plt.xticks(rotation=20)

def _coerce_num(s): return pd.to_numeric(s, errors="coerce")

def load_and_enrich(seg_path):
    if not os.path.exists(seg_path):
        raise FileNotFoundError(f"Missing {seg_path}.")
    seg = pd.read_csv(seg_path)

    # --- Normalize column names ---
    rename_map = {}
    if "Lighting Condition" in seg.columns: rename_map["Lighting Condition"] = "Lighting"
    if "N-back Level" in seg.columns:       rename_map["N-back Level"]       = "Nback"
    if "mean_bino" in seg.columns and "pupil_mean_mm" not in seg.columns:
        rename_map["mean_bino"] = "pupil_mean_mm"
    seg = seg.rename(columns=rename_map)

    # Required basics
    needed_basic = {"Participant","Lighting","Nback","pupil_mean_mm"}
    missing_basic = needed_basic - set(seg.columns)
    if missing_basic:
        raise ValueError(f"{seg_path} missing required columns: {sorted(missing_basic)}")

    # Try to ensure duration_s
    if "duration_s" not in seg.columns:
        if {"block_start_s","block_end_s"} <= set(seg.columns):
            seg["duration_s"] = _coerce_num(seg["block_end_s"]) - _coerce_num(seg["block_start_s"])
        elif {"start_s","end_s"} <= set(seg.columns):
            seg["duration_s"] = _coerce_num(seg["end_s"]) - _coerce_num(seg["start_s"])
        elif {"n_samples","approx_hz"} <= set(seg.columns):
            seg["duration_s"] = _coerce_num(seg["n_samples"]) / _coerce_num(seg["approx_hz"])
        else:
            seg["duration_s"] = np.nan  # will be tolerated in QC

    # Try to ensure samples
    if "samples" not in seg.columns:
        if "n_samples" in seg.columns:
            seg["samples"] = _coerce_num(seg["n_samples"])
        elif {"duration_s","approx_hz"} <= set(seg.columns):
            seg["samples"] = _coerce_num(seg["duration_s"]) * _coerce_num(seg["approx_hz"])
        else:
            seg["samples"] = np.nan

    # Coerce types
    seg["Lighting"] = pd.Categorical(seg["Lighting"], categories=LIGHTING_ORDER, ordered=True)
    seg["Nback"]    = pd.Categorical(_coerce_num(seg["Nback"]), categories=[1,2,3], ordered=True)
    seg["pupil_mean_mm"] = _coerce_num(seg["pupil_mean_mm"])
    seg["duration_s"]    = _coerce_num(seg["duration_s"])
    seg["samples"]       = _coerce_num(seg["samples"])

    # Save an enriched copy for debugging
    outdir = os.path.dirname(seg_path) or "."
    seg.to_csv(os.path.join(outdir, "segmented_per_trial_enriched.csv"), index=False)
    return seg

def apply_qc(seg, min_mm, max_mm, min_dur, min_samples):
    # Only drop when a check can be evaluated (NaN passes that check)
    pupil_ok   = seg["pupil_mean_mm"].between(min_mm, max_mm)
    dur_ok     = seg["duration_s"].isna() | (seg["duration_s"] >= float(min_dur))
    samples_ok = seg["samples"].isna()    | (seg["samples"]    >= int(min_samples))
    mask_good = pupil_ok & dur_ok & samples_ok
    return seg[mask_good].copy(), seg[~mask_good].copy()

def participant_means(seg_good):
    part = (seg_good.groupby(["Participant","Lighting","Nback"], observed=True, as_index=False)
                  .agg(pupil_mean_mm=("pupil_mean_mm","mean"),
                       trials_contributed=("pupil_mean_mm","size")))
    part["Nback_str"] = part["Nback"].astype(int).astype(str)
    return part

def group_summary(part):
    rows=[]
    for lc in LIGHTING_ORDER:
        for nb in [1,2,3]:
            sub = part[(part["Lighting"]==lc) & (part["Nback"].astype(int)==nb)]["pupil_mean_mm"]
            if sub.empty: continue
            x = pd.to_numeric(sub, errors="coerce").dropna()
            rows.append({"Lighting":lc, "Nback":nb,
                         "Mean_mm":float(x.mean()), "SD_mm":float(x.std(ddof=1)),
                         "n_participants":int(x.shape[0])})
    return pd.DataFrame(rows)

def write_overleaf_table(summary, out_tex):
    lines=[r"\begin{table}[h]",r"  \centering",
           r"  \caption{Mean pupil diameter (mm) and SD across lighting conditions and N-back levels (cleaned).}",
           r"  \label{tab:pupil_mm_clean}", r"  \begin{tabular}{lccc}", r"    \toprule",
           r"    \textbf{Lighting condition} & \textbf{1-back} & \textbf{2-back} & \textbf{3-back} \\", r"    \midrule"]
    for lc in LIGHTING_ORDER:
        row=[lc.replace("%", r"\%")]
        for nb in [1,2,3]:
            sub = summary[(summary["Lighting"]==lc) & (summary["Nback"]==nb)]
            row.append("--" if sub.empty else f"{sub['Mean_mm'].iloc[0]:.2f} ({sub['SD_mm'].iloc[0]:.2f})")
        lines.append(f"    {row[0]} & {row[1]} & {row[2]} & {row[3]} \\\\")
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    with open(out_tex,"w") as f: f.write("\n".join(lines))

def plot_bars(part_df, out_png, overlay_points=False):
    order=[lc for lc in LIGHTING_ORDER if lc in part_df["Lighting"].unique().tolist()]
    plt.figure(figsize=(10,6))
    ax = sns.barplot(
        data=part_df, x="Lighting", y="pupil_mean_mm",
        hue="Nback", hue_order=HUE_ORDER, order=order,
        estimator="mean", errorbar="sd",
        palette=PALETTE, saturation=1.0, linewidth=0
    )
    ax.set_ylabel("Pupil diameter (mm)"); ax.set_xlabel("Lighting Condition"); _finish(ax)
    if overlay_points:
        rng=np.random.default_rng(42); xpos={lc:i for i,lc in enumerate(order)}; offset={1:-0.25,2:0.0,3:0.25}
        for (lc, nb), g in part_df.groupby(["Lighting","Nback"]):
            xi=xpos.get(lc); 
            if xi is None: continue
            xs=xi + offset[int(nb)] + rng.uniform(-0.06,0.06,size=len(g))
            plt.plot(xs, g["pupil_mean_mm"], "o", alpha=0.6, color="#000000", markersize=4)
    plt.tight_layout(); plt.savefig(out_png, dpi=300, bbox_inches="tight"); plt.close()

def main(seg_path, min_mm, max_mm, min_dur, min_samples, overlay_points):
    outdir="outputs_eye"; os.makedirs(outdir, exist_ok=True)
    seg = load_and_enrich(seg_path)
    seg_good, seg_bad = apply_qc(seg, min_mm, max_mm, min_dur, min_samples)

    seg_bad.to_csv(os.path.join(outdir,"pupil_outlier_blocks.csv"), index=False)
    part = participant_means(seg_good)
    part.to_csv(os.path.join(outdir,"pupil_participant_by_lighting_nback_clean.csv"), index=False)

    summary = group_summary(part)
    summary.to_csv(os.path.join(outdir,"pupil_summary_by_lighting_nback_clean.csv"), index=False)

    if not summary.empty:
        (summary.pivot(index="Nback", columns="Lighting", values="Mean_mm")
                .to_csv(os.path.join(outdir,"pupil_mean_pivot_clean.csv")))
        (summary.assign(mean_sd=summary["Mean_mm"].round(2).astype(str)+" ("+summary["SD_mm"].round(2).astype(str)+")")
                .pivot(index="Nback", columns="Lighting", values="mean_sd")
                .to_csv(os.path.join(outdir,"pupil_mean_sd_pivot_clean.csv")))

    cov = (part.groupby(["Lighting","Nback"]).size().unstack(fill_value=0).reindex(LIGHTING_ORDER))
    cov.to_csv(os.path.join(outdir,"coverage_counts_by_lighting_nback_clean.csv"))

    write_overleaf_table(summary, os.path.join(outdir,"table_pupil_mm_by_lighting_nback_clean.tex"))
    plot_bars(part, os.path.join(outdir,"pupil_mm_by_lighting_nback_clean.png"), overlay_points=overlay_points)
    print("Pupil analysis complete. See ./outputs_eye for CSVs, table, and figure.")

if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--seg", default="outputs_eye/segmented_per_trial.csv", help="Path to segmented_per_trial.csv")
    ap.add_argument("--min-mm", type=float, default=1.0)
    ap.add_argument("--max-mm", type=float, default=8.0)
    ap.add_argument("--min-dur", type=float, default=60.0)
    ap.add_argument("--min-samples", type=int, default=1000)
    ap.add_argument("--overlay-points", action="store_true")
    args=ap.parse_args()
    main(args.seg, args.min_mm, args.max_mm, args.min_dur, args.min_samples, args.overlay_points)
