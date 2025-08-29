import pandas as pd

# Load the CSV
try:
    df = pd.read_csv('/Users/snakshatram/Downloads/Thesis/Thesis-Data-collection/Data_Analysis/Behavoiural_metrics/Accuracy/outputs/accuracy_individual.csv')
except FileNotFoundError:
    print("Error: CSV file not found. Check the file path.")
    exit()

# Define lighting map
lighting_map = {
    'Complete Darkness (0–5 lux)': 'dark',
    'Rather Dark (10–50 lux)': 'rath_da',
    'Low Light (≈200 lux)': 'low_li',
    'Rather Bright (300–500 lux)': 'rath_br',
    'Bright Light (>1000 lux)': 'bri_li'
}

# Remove duplicates (if any)
df = df.drop_duplicates(subset=['Participant', 'Trial', 'Run ID', 'N-back Level', 'Lighting Condition'])

# Pivot the data
df['N-back Level'] = df['N-back Level'].astype(str) + 'ba_' + df['Lighting Condition'].map(lighting_map)
pivot_df = df.pivot(index='Participant', columns='N-back Level', values='accuracy').reset_index()

# Assign participant IDs (P1 to P17, plus P18 as placeholder)
pivot_df['participants'] = [f"P{i+1}" for i in range(len(pivot_df))]
if len(pivot_df) < 18:
    missing_rows = 18 - len(pivot_df)
    for i in range(missing_rows):
        pivot_df = pivot_df.append({'participants': f"P{len(pivot_df) + 1}", 'Participant': f"Missing_P{len(pivot_df) + 1}"}, ignore_index=True)

# Sort columns and ensure all expected columns are present
expected_columns = ['participants'] + [f"{n}ba_{l}" for n in ['1', '2', '3'] for l in ['dark', 'rath_da', 'low_li', 'rath_br', 'bri_li']]
pivot_df = pivot_df[['participants'] + [col for col in expected_columns if col != 'participants']]

# Fill NaN for missing data with 'Missing'
pivot_df.fillna('Missing', inplace=True)

# Export to Excel
try:
    with pd.ExcelWriter('/Users/snakshatram/Downloads/sri_statistics.xlsx', mode='a', engine='openpyxl', if_sheet_exists='replace') as writer:
        pivot_df.to_excel(writer, sheet_name='Accuracy', index=False)
    print("Data successfully written to sri_statistics.xlsx")
except PermissionError:
    print("Error: Excel file is open or lacks write permissions. Close the file and try again.")
except Exception as e:
    print(f"Error writing to Excel: {e}")