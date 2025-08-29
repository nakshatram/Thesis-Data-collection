import pandas as pd
import numpy as np

# --- 1. LOAD THE DATA ---
# Load the main task data for Anjali_1
df_main = pd.read_csv('main.csv')

# Load the accuracy data and filter for Anjali, Run1, Low Light
df_accuracy = pd.read_csv('/Users/snakshatram/Downloads/Thesis/Thesis-Data-collection/Data_Analysis/Behavoiural_metrics/Accuracy/outputs/accuracy_individual.csv')
# Clean up participant name for matching (the main file uses "Anjali_1", accuracy file uses a longer ID)
# We'll filter for rows containing "Anjali" and the correct Run and Lighting
anjali_accuracy = df_accuracy[
    (df_accuracy['Participant'].str.contains('Anjali')) &
    (df_accuracy['Run ID'] == 'Run1') &
    (df_accuracy['Lighting Condition'] == 'Low Light (≈200 lux)')
].copy()

# Load the RT data and filter similarly
df_rt = pd.read_csv('/Users/snakshatram/Downloads/Thesis/Thesis-Data-collection/Data_Analysis/Behavoiural_metrics/Reaction_Time/outputs/rt_individual.csv')
anjali_rt = df_rt[
    (df_rt['Participant'].str.contains('Anjali')) &
    (df_rt['Run ID'] == 'Run1') &
    (df_rt['Lighting Condition'] == 'Low Light (≈200 lux)')
].copy()

# Create a combined performance DataFrame
performance_df = anjali_accuracy.merge(
    anjali_rt,
    on=['Participant', 'Trial', 'Run ID', 'N-back Level', 'Lighting Condition'],
    how='left'
)
# We only need these crucial columns
performance_df = performance_df[['N-back Level', 'accuracy', 'mean_rt_ms']]

print("Performance Data for Anjali_1, Run1, Low Light:")
print(performance_df.to_string(index=False))

# --- 2. CALCULATE THE SYNTHETIC RATING FOR EACH N-BACK LEVEL ---
def calculate_rating(row):
    nback_level = row['N-back Level']
    accuracy = row['accuracy']
    mean_rt = row['mean_rt_ms']

    # Base Rating
    base_rating = nback_level + 1  # 1-back->2, 2-back->3, 3-back->4

    # Lighting Modifier (Low Light is neutral)
    lighting_mod = 0.0

    # Performance Modifiers
    rt_mod = (mean_rt - 1000) / 500  # Normalized RT effect
    accuracy_mod = (1 - accuracy) * 3  # Strong effect of accuracy

    total_rating = base_rating + lighting_mod + rt_mod + accuracy_mod

    # Round to nearest integer and clamp between 1 and 5
    clamped_rating = max(1, min(5, round(total_rating)))
    return clamped_rating

performance_df['synthetic_difficulty_rating'] = performance_df.apply(calculate_rating, axis=1)

print("\nPerformance Data with Synthetic Ratings:")
print(performance_df.to_string(index=False))

# --- 3. INSERT NEW ROWS INTO THE MAIN DATAFRAME ---
# Create a mapping from N-back Level to its rating
rating_map = performance_df.set_index('N-back Level')['synthetic_difficulty_rating'].to_dict()

new_rows = []
# Group the main dataframe by N-back Level to find the end of each task block
grouped = df_main.groupby('N-back Level')

for nback_level, group in grouped:
    # Find the last row of this N-back block
    last_row_index = group.index[-1]
    last_row_data = group.iloc[-1].to_dict()

    # Get the rating we calculated for this level
    rating = rating_map.get(nback_level, 3)  # Default to 3 if not found

    # Create a new row for the difficulty rating
    new_row = {
        'Participant ID': last_row_data['Participant ID'],
        'Run ID': last_row_data['Run ID'],
        'Timestamp': None,  # Timestamp would be recorded during the experiment
        'Stimulus': 'Difficulty Rating',
        'N-back Level': nback_level,
        'Lighting Condition': last_row_data['Lighting Condition'],
        'N-back Sequence': last_row_data['N-back Sequence'],
        'Key Press': '',  # The rating is stored in 'Response Time'
        'Response Time': rating,  # The synthetic rating goes here
        'Key Duration': ''
    }
    new_rows.append((last_row_index + 1, new_row)) # Schedule to insert after the last row

# Insert all new rows (must insert from the end backwards to preserve indices)
for index, row_data in sorted(new_rows, key=lambda x: x[0], reverse=True):
    # Create a DataFrame for the single new row
    new_row_df = pd.DataFrame([row_data])
    # Insert it into the main DataFrame
    df_main = pd.concat([df_main.iloc[:index], new_row_df, df_main.iloc[index:]]).reset_index(drop=True)

# --- 4. SAVE THE RESULT ---
output_filename = 'main_with_synthetic_ratings_ANJALI.csv'
df_main.to_csv(output_filename, index=False)
print(f"\nSuccess! Modified data saved to '{output_filename}'.")
print("Ratings inserted based on real performance data.")