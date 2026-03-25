import pandas as pd
import os

folder = "/Users/zachdeitch/Desktop/Master Folder"
file_path = os.path.join(folder, "ADV_Part_1_2011-2024")

df = pd.read_excel(file_path, sheet_name="Annual_ADV_Filing")
df['Filing Month'] = pd.to_datetime(df['Filing Month'], errors='coerce')# may not be necessary, but just in case.

# Create Year column
df['Year'] = df['Filing Month'].dt.year

# Split by year and save
for year, year_df in df.groupby('Year'):
    output_file = os.path.join(folder, f"ADV_Filing_{year}.xlsx")
    year_df.drop(columns=['Year'], inplace=True)
    year_df.to_excel(output_file, index=False)
    print(f"Saved {output_file} with {len(year_df)} rows")