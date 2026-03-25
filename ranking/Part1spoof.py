import os
import pandas as pd

# ---------------- Robust CSV loader ---------------- #
def robust_read_csv(file_path):
    attempts = [
        {'sep': ',', 'encoding': 'utf-8'},
        {'sep': ',', 'encoding': 'latin1'},
        {'sep': '\t', 'encoding': 'utf-8'},
        {'sep': '\t', 'encoding': 'latin1'},
    ]
    for attempt in attempts:
        try:
            df = pd.read_csv(
                file_path,
                sep=attempt['sep'],
                encoding=attempt['encoding'],
                engine='python',
                on_bad_lines='skip'
            )
            if df.shape[1] > 1:
                return df
        except Exception:
            continue
    print(f"⚠️ Failed to read {os.path.basename(file_path)}")
    return pd.DataFrame()

# ---------------- Single-month processing ---------------- #
def clean_frame(df):
    cols = ['FilingID','DateSubmitted','1A','1B1','1F1-City','1F1-State','1F1-Country','1F3','1F5','1O','1OAmount',
        '5D3a','5D3b','5D3c','5D3d','5D3e','5D3f','5D3g','5D3h','5D3i','5D3j','5D3k',
        '5D3l','5D3m','5D3n','5F2c']
    frame = df[cols]
    frame = frame.rename(columns={
        '1A':'Legal Name','1B1':'Short Name','1F1-City':'City','1F1-State':'State','1F1-Country':'Country',
        '1F3':'Phone','1F5':'# Alt Offices','1O':'Over 1B','1OAmount':'AUM',
        '5D3a':'AUM w individuals','5D3b':'AUM w high nw individuals','5D3c':'AUM w banks/thrift institutions',
        '5D3d':'AUM w investment companies','5D3e':'AUM w business development companies','5D3f':'AUM w pooled vehicles',
        '5D3g':'AUM w pension and profit sharing plans','5D3h':'AUM w charitable organizations','5D3i':'AUM w government entities',
        '5D3j':'AUM w other investment advisors','5D3k':'AUM w insurance companies','5D3l':'AUM w sovereign wealth funds',
        '5D3m':'AUM w corps or businesses not listed','5D3n':'AUM w other','5F2c':'Total RAUM'
    })
    return frame

def get_specific_csv2(folder, substring):
    all_dfs = []
    if not os.path.isdir(folder):
        return pd.DataFrame()
    for filename in os.listdir(folder):
        if filename.endswith('.csv') and substring in filename:
            file_path = os.path.join(folder, filename)
            temp_df = robust_read_csv(file_path)
            if not temp_df.empty:
                all_dfs.append(temp_df)
    if not all_dfs:
        return pd.DataFrame()
    return pd.concat(all_dfs, ignore_index=True)

def add_flag(df, suits_df, column_name):
    if 'FilingID' not in suits_df.columns:
        df[column_name] = 'N'
        return df
    suits_df = suits_df.drop_duplicates(subset=['FilingID'])
    ids = set(suits_df['FilingID'])
    df[column_name] = df['FilingID'].apply(lambda x: 'Y' if x in ids else 'N')
    return df

def add_organization_form(df, folder):
    base_b = get_specific_csv2(folder, 'IA_ADV_Base_B')
    if base_b.empty or 'FilingID' not in base_b.columns or '3A' not in base_b.columns:
        df['Organization Form'] = None
        return df
    base_b['Organization Form'] = base_b.apply(
        lambda row: row['3A-Other'] if str(row.get('3A','')).strip()=='Other(specify)' else row.get('3A',''),
        axis=1
    )
    base_b_form = base_b[['FilingID','Organization Form']].drop_duplicates(subset=['FilingID'])
    merged = df.merge(base_b_form, on='FilingID', how='left')
    cols = list(merged.columns)
    if 'Short Name' in cols and 'Organization Form' in cols:
        cols.insert(cols.index('Short Name')+1, cols.pop(cols.index('Organization Form')))
        merged = merged[cols]
    return merged

def add_website(df, folder):
    website_df = get_specific_csv2(folder, 'IA_Schedule_D_1I')
    if website_df.empty or 'FilingID' not in website_df.columns or 'Website' not in website_df.columns:
        df['Website'] = None
        return df
    website_subset = website_df[['FilingID','Website']].drop_duplicates(subset=['FilingID'])
    merged = df.merge(website_subset, on='FilingID', how='left')
    cols = list(merged.columns)
    if 'Organization Form' in cols and 'Website' in cols:
        cols.insert(cols.index('Organization Form')+1, cols.pop(cols.index('Website')))
        merged = merged[cols]
    return merged

def add_fund_type(df, folder):
    fund_df = get_specific_csv2(folder, 'IA_Schedule_D_7B1_')
    if fund_df.empty:
        df['Fund Type'] = 'N/A'
        return df
    for col in ['FilingID','Fund Type']:
        if col not in fund_df.columns:
            df['Fund Type'] = 'N/A'
            return df
    if 'Fund Type Other' in fund_df.columns:
        fund_df['Fund Type'] = fund_df.apply(
            lambda row: f"{row['Fund Type']} / {row['Fund Type Other']}"
            if str(row['Fund Type']).strip()=='Other Private Fund' and pd.notna(row['Fund Type Other'])
            else row['Fund Type'],
            axis=1
        )
    fund_subset = fund_df[['FilingID','Fund Type']].drop_duplicates(subset=['FilingID'])
    merged = df.merge(fund_subset, on='FilingID', how='left')
    merged['Fund Type'] = merged['Fund Type'].fillna('N/A')
    cols = list(merged.columns)
    if 'Organization Form' in cols and 'Fund Type' in cols:
        cols.insert(cols.index('Organization Form')+1, cols.pop(cols.index('Fund Type')))
        merged = merged[cols]
    return merged

def format_currency(value):
    try:
        num = float(str(value).replace(',', ''))
        return f"${num:,.0f}"
    except:
        return value

def process_month(folder_path):
    register_df = get_specific_csv2(folder_path, 'IA_ADV_Base_A')
    if register_df.empty:
        return pd.DataFrame()
    registered_clean = clean_frame(register_df)
    

    civil_cases = get_specific_csv2(folder_path, 'IA_DRP_Civil')
    master = add_flag(registered_clean, civil_cases, 'Civil Suit')

    criminal = get_specific_csv2(folder_path, 'IA_DRP_Criminal')
    master = add_flag(master, criminal, 'Criminal Suit')

    reg = get_specific_csv2(folder_path, 'IA_DRP_Regulatory')
    master = add_flag(master, reg, 'Regulatory Suit')

    master = add_organization_form(master, folder_path)
    master = add_website(master, folder_path)
    master = add_fund_type(master, folder_path)

    # Format AUM columns
    aum_cols = ['AUM w individuals','AUM w high nw individuals','AUM w banks/thrift institutions',
                'AUM w investment companies','AUM w business development companies','AUM w pooled vehicles',
                'AUM w pension and profit sharing plans','AUM w charitable organizations','AUM w government entities',
                'AUM w other investment advisors','AUM w insurance companies','AUM w sovereign wealth funds',
                'AUM w corps or businesses not listed','AUM w other','Total RAUM']
    for col in aum_cols:
        if col in master.columns:
            master[col] = master[col].apply(format_currency)

    return master

# ---------------- Annual processing ---------------- #
def run_annual_adv(big_folder_path):
    year = input("Which year do you want to process (e.g., 2025)? ").strip()
    all_months_df = []

    subfolders = [os.path.join(big_folder_path, f) for f in os.listdir(big_folder_path)
                  if os.path.isdir(os.path.join(big_folder_path, f)) and year in f]

    # Sort folders by month (assumes YYYYMMDD in folder name)
    def extract_month(folder_path):
        try:
            folder_name = os.path.basename(folder_path)
            month_str = folder_name.split('_')[3]  # 'YYYYMMDD'
            return int(month_str[4:6])
        except:
            return 13
    subfolders = sorted(subfolders, key=extract_month)

    if not subfolders:
        print(f"No subfolders found for year {year}.")
        return

    output_excel = f"ADV_Part_1_2011-2024"

    with pd.ExcelWriter(output_excel, engine='openpyxl') as writer:
        for folder in subfolders:
            folder_name = os.path.basename(folder)
            month_str = folder_name.split('_')[3][:6]
            sheet_name = f"{month_str[:4]}-{month_str[4:]}"  # YYYY-MM

            master_df = process_month(folder)
            if not master_df.empty:
                master_df.to_excel(writer, sheet_name=sheet_name, index=False)
                master_df['Month'] = pd.to_datetime(master_df['DateSubmitted'], errors='coerce').dt.to_period('M').astype(str) #replaced line 195
                all_months_df.append(master_df)
                print(f"{sheet_name} sheet written with {len(master_df)} rows.")
            else:
                print(f"{sheet_name} processed but no data found.")

        # Combined Annual sheet with Month column as first column
        if all_months_df:
            combined_df = pd.concat(all_months_df, ignore_index=True)
            
            # Move 'Month' to the first column and rename it
            combined_df.insert(0, 'Filing Month', combined_df.pop('Month'))
            
            combined_df.to_excel(writer, sheet_name="Annual_ADV_Filing", index=False)
            


    print(f"\nAll processing done. Excel saved as {output_excel}")

# ---------------- Run ---------------- #
if __name__ == "__main__":
    folder_path = input("Drag your big folder here (or type full path): ").strip().strip('"').strip("'")
    
    # Change working directory
    os.chdir(folder_path)
    print(f"Working directory set to: {os.getcwd()}")

    # Run the annual ADV processing
    run_annual_adv(folder_path)
