import pandas as pd

part = pd.read_csv("outputs_eye/participant_by_lighting_nback.csv")

# List the largest pupil means
print(part.sort_values("pupil_mean_mm", ascending=False).head(10))

# Flag improbable pupil means for review (outside 1–8 mm)
sus = part[(part["pupil_mean_mm"] < 1.0) | (part["pupil_mean_mm"] > 8.0)]
sus.to_csv("outputs_eye/pupil_outlier_blocks.csv", index=False)
print("Flagged rows saved to outputs_eye/pupil_outlier_blocks.csv")

# If you want plots without those outliers (for presentation hygiene only):
part_clean = part[part["pupil_mean_mm"].between(1.0, 8.0)]
