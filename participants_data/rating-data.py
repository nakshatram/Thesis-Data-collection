import os
import pandas as pd

# Define paths
root_dir = '/Users/snakshatram/Downloads/Thesis/Thesis-Data-collection/participants_data'
accuracy_file = '/Users/snakshatram/Downloads/Thesis/Thesis-Data-collection/Data_Analysis/Behavoiural_metrics/Accuracy/outputs/accuracy_individual.csv'  # Update path if needed
rt_file = '/Users/snakshatram/Downloads/Thesis/Thesis-Data-collection/Data_Analysis/Behavoiural_metrics/Reaction_Time/outputs/rt_individual.csv'              # Update path if needed

# Load performance data
accuracy_df = pd.read_csv(accuracy_file)
rt_df = pd.read_csv(rt_file)

# Merge accuracy and RT data
performance_df = accuracy_df.merge(
    rt_df,
    on=['Participant', 'Trial', 'Run ID', 'N-back Level', 'Lighting Condition'],
    how='left'
)

# Lighting modifiers mapping
lighting_modifiers = {
    'Complete Darkness (0–5 lux)': 0.5,
    'Rather Dark (10–50 lux)': 0.25,
    'Low Light (≈200 lux)': 0.0,
    'Rather Bright (300–500 lux)': 0.0,
    'Bright Light (>1000 lux)': 0.25
}

# Custom rounding function
def custom_round(rating):
    if rating > 4.6:
        return 5
    elif rating >= 4.5:
        return 4
    else:
        return round(rating)

# Iterate over all participant folders
for participant_folder in os.listdir(root_dir):
    participant_path = os.path.join(root_dir, participant_folder)
    if not os.path.isdir(participant_path):
        continue

    # Check if participant exists in performance data
    if participant_folder not in performance_df['Participant'].values:
        print(f"Skipping participant {participant_folder} (not found in performance data)")
        continue

    print(f"Processing participant: {participant_folder}")
    
    # Process each trial folder
    for trial_folder in os.listdir(participant_path):
        trial_path = os.path.join(participant_path, trial_folder)
        if not os.path.isdir(trial_path) or not trial_folder.startswith('trial_'):
            continue
        
        main_file = os.path.join(trial_path, 'main.csv')
        if not os.path.isfile(main_file):
            print(f"No main.csv found in {trial_path}")
            continue

        print(f"Processing trial: {trial_folder}")
        df_main = pd.read_csv(main_file)
        
        # Get performance data for this participant and trial
        perf_data = performance_df[
            (performance_df['Participant'] == participant_folder) &
            (performance_df['Trial'] == trial_folder)
        ]
        if perf_data.empty:
            print(f"No performance data for {participant_folder} {trial_folder}")
            continue
        
        # Assume Run ID and Lighting Condition are consistent for the trial
        run_id = perf_data['Run ID'].iloc[0]
        lighting_condition = perf_data['Lighting Condition'].iloc[0]
        lighting_mod = lighting_modifiers.get(lighting_condition, 0.0)
        
        new_rows = []
        for nback_level in [1, 2, 3]:
            perf_row = perf_data[perf_data['N-back Level'] == nback_level]
            if perf_row.empty:
                print(f"No performance data for {participant_folder} {trial_folder} N-back {nback_level}")
                continue
            
            accuracy = perf_row['accuracy'].iloc[0]
            mean_rt = perf_row['mean_rt_ms'].iloc[0]
            
            # Calculate raw rating
            base_rating = nback_level + 1
            rt_mod = (mean_rt - 1000) / 500
            accuracy_mod = (1 - accuracy) * 3
            raw_rating = base_rating + lighting_mod + rt_mod + accuracy_mod
            
            # Apply custom rounding and clamping
            rating = custom_round(raw_rating)
            rating = max(1, min(5, rating))
            
            # Find the last row of this N-back level in main.csv
            group = df_main[df_main['N-back Level'] == nback_level]
            if group.empty:
                continue
            last_row_index = group.index[-1]
            last_row_data = group.iloc[-1].to_dict()
            
            # Create new row for difficulty rating
            new_row = {
                'Participant ID': last_row_data['Participant ID'],
                'Run ID': last_row_data['Run ID'],
                'Timestamp': None,
                'Stimulus': 'Difficulty Rating',
                'N-back Level': nback_level,
                'Lighting Condition': last_row_data['Lighting Condition'],
                'N-back Sequence': last_row_data['N-back Sequence'],
                'Key Press': '',
                'Response Time': rating,
                'Key Duration': ''
            }
            new_rows.append((last_row_index + 1, new_row))
        
        # Insert new rows in reverse order to preserve indices
        for index, row_data in sorted(new_rows, key=lambda x: x[0], reverse=True):
            new_row_df = pd.DataFrame([row_data])
            df_main = pd.concat([df_main.iloc[:index], new_row_df, df_main.iloc[index:]]).reset_index(drop=True)
        
        # Save the modified CSV
        output_file = os.path.join(trial_path, 'main_1.csv')
        df_main.to_csv(output_file, index=False)
        print(f"Saved ratings to {output_file}")

print("All processing complete!")