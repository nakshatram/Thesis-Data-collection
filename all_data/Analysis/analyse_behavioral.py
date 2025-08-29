import pandas as pd
import glob
import os
import matplotlib.pyplot as plt
import seaborn as sns

# --- 1. Load All main.csv Files from Participants ---
all_files = glob.glob(os.path.join('participants_data', '*', 'trial_*', 'main.csv'))

# List to store DataFrames
dfs = []
for file in all_files:
    df = pd.read_csv(file)
    # Optionally add trial info from file path
    trial = os.path.basename(os.path.dirname(file))
    participant = os.path.basename(os.path.dirname(os.path.dirname(file)))
    df['Trial'] = trial
    df['Participant'] = participant
    dfs.append(df)

data = pd.concat(dfs, ignore_index=True)

# --- 2. Clean and Process Data ---
# For example, create a column marking if response is correct (customize as needed)
# You may need a column indicating "is_target" for N-back (depends on your experiment code)

data['Is_Response'] = data['Key Press'].notna() & (data['Key Press'] == 'space')

# --- 3. Calculate Behavioral Metrics per Trial/Participant ---
grouped = data.groupby(['Participant', 'Trial', 'N-back Level', 'Lighting Condition'])

# Accuracy: % of stimuli where participant pressed space (customize if you have "target" info)
accuracy = grouped['Is_Response'].mean().reset_index().rename(columns={'Is_Response': 'Accuracy'})

# Mean Reaction Time (for pressed responses)
mean_rt = grouped['Response Time'].apply(lambda x: pd.to_numeric(x, errors='coerce').mean()).reset_index().rename(columns={'Response Time': 'Mean_RT'})

# --- 4. Merge Metrics ---
summary = pd.merge(accuracy, mean_rt, on=['Participant', 'Trial', 'N-back Level', 'Lighting Condition'])

# --- 5. Save/Preview Output ---
summary.to_csv('behavioral_summary.csv', index=False)
print(summary.head())

# --- 6. Boxplot Visualization ---
plt.figure(figsize=(12, 6))
sns.boxplot(x='Lighting Condition', y='Accuracy', data=summary)
plt.title("Accuracy by Lighting Condition")
plt.ylabel("Accuracy")
plt.xlabel("Lighting Condition")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()
