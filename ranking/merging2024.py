import pandas as pd
import os

master_folder = "/Users/zachdeitch/Desktop/Master Folder"

part1 = pd.read_excel(os.path.join(master_folder, "ADV_Filing_2024.xlsx"))
part2 = pd.read_excel(os.path.join(master_folder, "ADV_Brochures_Complete_Results_20260325_061454.xlsx"))

part1.columns = part1.columns.str.strip()
part2.columns = part2.columns.str.strip()

# Coerce both to int
part1["FilingID"] = pd.to_numeric(part1["FilingID"], errors="coerce")
part2["FilingID"] = pd.to_numeric(part2["FilingID"], errors="coerce")

merged = part1.merge(part2, on="FilingID", how="inner")

print(f"Part 1 rows: {len(part1)}")
print(f"Part 2 rows: {len(part2)}")
print(f"Merged rows: {len(merged)}")
print(f"Unique firms: {merged['Legal Name'].nunique()}")

merged.to_csv(os.path.join(master_folder, "FINALTABLE_2024.csv"), index=False)
print("Saved FINALTABLE_2024.csv")

print(len(merged))