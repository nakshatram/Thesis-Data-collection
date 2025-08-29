import pandas as pd
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.multicomp import MultiComparison
import seaborn as sns
import matplotlib.pyplot as plt

# ---- Load your Excel file ----
file = "/Users/snakshatram/Downloads/sri_statistics_recalculated.xlsx"

# Load Accuracy sheet
df_wide = pd.read_excel(file, sheet_name="Accuracy")

# Reshape from wide → long format
df_long = df_wide.melt(id_vars=["Participant"], var_name="Condition", value_name="Accuracy")

# Split Condition into Nback and Lighting
df_long["Nback"] = df_long["Condition"].str.extract(r"(\d)ba")[0].astype(int)
df_long["Lighting"] = df_long["Condition"].str.replace(r"\dba_", "", regex=True)

# ---- Two-way ANOVA with Participant as block ----
model = ols("Accuracy ~ C(Lighting) * C(Nback) + C(Participant)", data=df_long).fit()
anova_table = sm.stats.anova_lm(model, typ=2)
print("\n=== Two-way ANOVA: Accuracy ===")
print(anova_table)

# ---- Post-hoc Lighting (Tukey HSD) ----
mc = MultiComparison(df_long["Accuracy"], df_long["Lighting"])
posthoc_lighting = mc.tukeyhsd()
print("\n=== Post-hoc Lighting ===")
print(posthoc_lighting.summary())

# ---- Post-hoc Nback (Tukey HSD) ----
mc2 = MultiComparison(df_long["Accuracy"], df_long["Nback"])
posthoc_nback = mc2.tukeyhsd()
print("\n=== Post-hoc Nback ===")
print(posthoc_nback.summary())

# ---- Save results ----
with pd.ExcelWriter("anova_accuracy_results.xlsx") as writer:
    anova_table.to_excel(writer, sheet_name="ANOVA")
    pd.DataFrame(posthoc_lighting.summary().data).to_excel(writer, sheet_name="Posthoc_Lighting", index=False)
    pd.DataFrame(posthoc_nback.summary().data).to_excel(writer, sheet_name="Posthoc_Nback", index=False)

print("✅ Results saved to anova_accuracy_results.xlsx")

# ---- Interaction Plot ----
plt.figure(figsize=(10,6))
sns.pointplot(data=df_long, x="Nback", y="Accuracy", hue="Lighting",
              ci="sd", dodge=True, markers="o", capsize=.1, errwidth=1.2)
plt.title("Interaction Plot: Lighting × N-back on Accuracy", fontsize=14)
plt.ylabel("Accuracy")
plt.xlabel("N-back Level")
plt.legend(title="Lighting Condition", bbox_to_anchor=(1.05, 1), loc="upper left")
plt.tight_layout()
plt.savefig("accuracy_interaction_plot.png", dpi=300)
plt.show()

print("📊 Interaction plot saved as accuracy_interaction_plot.png")
