import pandas as pd, numpy as np, glob, os, re

DATA_GLOB = os.path.join(
    '/Users/snakshatram/Downloads/Thesis/Thesis-Data-collection/participants_data',
    '*','trial_*','main.csv'
)

# 1) Load minimally
dfs=[]
for f in glob.glob(DATA_GLOB):
    d = pd.read_csv(f)
    d['__file__']=f
    dfs.append(d)
raw = pd.concat(dfs, ignore_index=True)

# 2) Show raw lighting variants and counts
raw_counts = (raw['Lighting Condition']
              .fillna('<<MISSING>>')
              .value_counts(dropna=False)
              .rename_axis('raw_label')
              .reset_index(name='rows'))
print("\nUnique lighting strings (top 20):\n", raw_counts.head(20))

# 3) Apply the same normalization func you used
def norm_lighting(s):
    if not isinstance(s,str): return np.nan
    x = s.strip().lower()
    x = re.sub(r'\s+',' ',x).replace('—','-').replace('–','-')
    if 'complete' in x and 'dark' in x: return "Complete Darkness (0–5 lux)"
    if 'rather dark' in x or ('dark' in x and ('10-50' in x or '10–50' in x)): return "Rather Dark (10–50 lux)"
    if 'low light' in x or '200' in x: return "Low Light (≈200 lux)"
    if 'rather bright' in x or ('300' in x and '500' in x): return "Rather Bright (300–500 lux)"
    if 'bright light' in x or '1000' in x: return "Bright Light (>1000 lux)"
    return np.nan

raw['Lighting_norm'] = raw['Lighting Condition'].apply(norm_lighting)

# 4) Rows that became NaN (these are the 90 dropped ones)
bad = raw[raw['Lighting_norm'].isna()]
print(f"\nRows with unknown lighting (n={len(bad)}). Showing 10:")
print(bad[['Participant ID','Run ID','Timestamp','Stimulus','Lighting Condition','__file__']].head(10))
bad.to_csv('outputs/omission_unknown_lighting_rows.csv', index=False)

# 5) Sanity: expected #targets per run (after reconstruction in your main script).
# If you want to check quickly here, you can at least peek at key press prevalence:
press_rate = (raw.assign(Pressed = raw['Key Press'].astype(str).str.lower().eq('space'))
                .groupby(['Participant ID','Run ID'])['Pressed']
                .mean().reset_index(name='press_rate'))
print("\nPress rate per run (rough check):\n", press_rate.describe())

# Optional: after you run analysis_omission.py, inspect per-run target counts:
per_unit = pd.read_csv('outputs/omission_rate_individual.csv')
print("\nAny runs with zero targets?")
print(per_unit[per_unit['targets']==0][['Participant','Run ID','N-back Level','Lighting Condition','targets']])
per_unit.groupby('N-back Level')['targets'].describe().to_csv('outputs/omission_targets_desc_by_nback.csv')
