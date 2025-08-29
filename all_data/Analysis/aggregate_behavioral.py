import pandas as pd
import glob, os

results = []

for part_path in glob.glob('participants_data/*'):
    part_id = os.path.basename(part_path)
    for main_file in glob.glob(f'{part_path}/trial_*/main.csv'):
        print(f"Processing: {main_file}")
        df = pd.read_csv(main_file)
        # Defensive: check if columns exist
        if 'N-back Level' not in df.columns or 'Lighting Condition' not in df.columns:
            print(f"  Warning: Column missing in {main_file}")
            print("  Columns:", df.columns)
            continue
        for nback in df['N-back Level'].unique():
            sub = df[df['N-back Level'] == nback]
            if sub.empty:
                continue
            lighting = sub['Lighting Condition'].iloc[0]
            accuracy = (sub['Key Press'] == 'space').sum() / len(sub)
            rt = pd.to_numeric(sub.loc[sub['Key Press'] == 'space', 'Response Time'], errors='coerce').mean()
            results.append({
                'Participant': part_id,
                'Lighting Condition': lighting,
                'N-back Level': nback,
                'Accuracy': accuracy,
                'Mean_RT': rt
            })

summary = pd.DataFrame(results)
print("Summary DataFrame shape:", summary.shape)
summary.to_csv('/Users/snakshatram/Downloads/Thesis/Thesis-Data-collection/output/behavioral_summary.csv', index=False)
