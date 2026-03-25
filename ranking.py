import pandas as pd
import numpy as np
import os

os.chdir("/Users/zachdeitch/Kudu Project/Ranking")

toy_tier1_portfolio = {
    "Advisory": 0,
    "Traditional": 0,
    "Private Capital": 0,
    "Alternatives": 0
}

def assign_class_bucket(row):
    t1 = str(row.get('Tier1', '')).strip()
    t2 = str(row.get('Tier2', '')).strip()
    t3 = str(row.get('Tier3', '')).strip()

    if t1 == 'Advisory':
        return 'RIA/Wealth Manager'
    elif t2 == 'Fixed Income':
        return 'Fixed Income'
    elif t3 == 'Hedge Funds':
        return 'Hedge Fund'
    elif t1 == 'Alternatives':
        return 'Alternatives'
    elif t1 == 'Private Capital' and t2 in ('Real Assets', 'Real Estate'):
        return 'Infrastructure'
    elif t1 == 'Private Capital':
        return 'Private Capital'
    else:
        return 'Other'

class_aum_ranges = {
    'RIA/Wealth Manager': (2e9,   10e9),
    'Fixed Income':       (10e9,  20e9),
    'Hedge Fund':         (2e9,   10e9),
    'Alternatives':       (700e6,  5e9),
    'Private Capital':    (500e6,  3e9),
    'Infrastructure':     (3e9,   15e9),
    'Other':              (500e6,  1e9),
}

# ─────────────────────────────────────────────
# Form D metrics (NOT IMPLEMENTED YET)
# ─────────────────────────────────────────────
def compute_formd_metrics():
    formd = pd.read_csv("formd_raw.csv")

    formd["FILING_DATE"] = pd.to_datetime(formd["FILING_DATE"], errors="coerce")
    formd["TOTALAMOUNTSOLD"] = pd.to_numeric(formd["TOTALAMOUNTSOLD"], errors="coerce")
    formd["TOTALOFFERINGAMOUNT"] = pd.to_numeric(
        formd["TOTALOFFERINGAMOUNT"].astype(str).str.replace(",","").str.strip(),
        errors="coerce"
    )

    results = []
    for legal_name, group in formd.groupby("legal_name"):
        latest_amount = (
            group.sort_values("FILING_DATE")
            .groupby("adv_fund_name")["TOTALAMOUNTSOLD"]
            .last()
            .max()
        )
        results.append({
            "Legal Name":    legal_name,
            "latest_amount": latest_amount,
        })

    df = pd.DataFrame(results)

    valid = df["latest_amount"].replace(0, np.nan).dropna()
    if len(valid) > 0:
        cap = valid.quantile(0.95)
        df["latest_amount_score"] = (
            df["latest_amount"].clip(upper=cap) / cap
        ).clip(0, 1).fillna(0)
    else:
        df["latest_amount_score"] = 0

    df["formd_score"] = df["latest_amount_score"]

    print(f"Firms with Form D data: {len(df)}")
    print(f"\nTop 10 by formd_score:")
    print(df.sort_values("formd_score", ascending=False).head(10)[[
        "Legal Name", "latest_amount", "formd_score"
    ]].to_string())

    return df


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
def deduplicate_firms(df):
    df = df.loc[:, ~df.columns.duplicated()].copy()
    
    if "Filing Month" in df.columns and "FilingMonth" not in df.columns:
        df = df.rename(columns={"Filing Month": "FilingMonth"})
    
    df["FilingMonth"] = df["FilingMonth"].astype(str)

    # Already one row per firm — nothing to do
    if df["Legal Name"].nunique() == len(df):
        return df

    # Add distance from March for each row
    df["_month"] = df["FilingMonth"].str.extract(r'-(\d{2})')[0].astype(float)
    df["_march_dist"] = (df["_month"] - 3).abs()

    # Sort so March rows come first, then pick first per firm
    df = df.sort_values("_march_dist")
    df = df.drop_duplicates(subset=["Legal Name"], keep="first")
    df = df.drop(columns=["_month", "_march_dist"])

    return df

# ─────────────────────────────────────────────
# Ranking Algorithm
# ─────────────────────────────────────────────
class RankingAlgorithm:

    def __init__(self, portfolio_counts_dict, current_df=None, prev_df=None, weights=None):
        DEFAULT_WEIGHTS = {
            'raum':            0.50,
            'diversification': 0.50,
            'raum_growth':     0.00,
            'formd':           0.00,  # not implemented
            'absolute_growth': 0.00,
            'relative_growth': 0.00,
        }
        self.portfolio_counts_dict = portfolio_counts_dict
        self.current_df            = current_df
        self.prev_df               = prev_df
        self.weights               = weights if weights is not None else DEFAULT_WEIGHTS.copy()
        self.tiers_extracted       = False
        self.yoy_computed          = False
        self.yoy_metrics           = None
        self.formd_df              = None

        # Validate weights
        total = sum(self.weights.values())
        if not np.isclose(total, 1.0):
            print(f"⚠️  Weights sum to {total:.3f}, not 1.0 — consider adjusting.")

    def _parse_raum(self, df):
        df = df.copy()
        df["Total RAUM"] = pd.to_numeric(
            df["Total RAUM"].astype(str)
            .str.replace('$','').str.replace(',','').str.strip(),
            errors='coerce'
        )
        return df


    ### Get one value for each year to compare

    # ─────────────────────────────────────────────
    # Year-on-year growth metrics
    # ─────────────────────────────────────────────
    def compute_yoy_growth(self):
        """
        Metric 1 — log absolute growth:
            log_growth = log(RAUM_cur) - log(RAUM_prev)

        Metric 2 — relative growth (vs Tier1 peers):
            relative_growth = log_growth - tier_mean_log_growth

        Both normalized to 0-1 via percentile clipping.
        Firms missing either year get 0.5 (neutral).
        """
        if self.current_df is None or self.prev_df is None:
            print("⚠️  No prev_df or current_df provided — skipping YoY growth.")
            return None

        #print("Computing year-on-year growth metrics...")

        cur = deduplicate_firms(self._parse_raum(self.current_df.copy()))
        prv = deduplicate_firms(self._parse_raum(self.prev_df.copy()))

        if "Tier1" not in cur.columns and "ClassificationString" in cur.columns:
            cur["Tier1"] = (
                cur["ClassificationString"]
                .str.split(";").str[0]
                .str.strip()
                .str.replace(r"^\d+:\s*", "", regex=True)
                .str.replace(r"\s*\([0-9\.]+\)\s*$", "", regex=True)
                .str.split(">").str[0]
                .str.strip()
            )

        merged = cur[["Legal Name", "Total RAUM", "Tier1"]].merge(
            prv[["Legal Name", "Total RAUM"]].rename(columns={"Total RAUM": "RAUM_prev"}),
            on="Legal Name", how="inner"
        ).rename(columns={"Total RAUM": "RAUM_cur"})

        merged = merged[
            (merged["RAUM_cur"] > 0) & (merged["RAUM_prev"] > 0) &
            merged["RAUM_cur"].notna() & merged["RAUM_prev"].notna()
        ]

        #print(f"Firms with valid RAUM in both years: {len(merged)}")

        # Metric 1: log absolute growth
        merged["log_growth"] = (
            np.log(merged["RAUM_cur"]) - np.log(merged["RAUM_prev"])
        )

        # Metric 2: relative growth vs Tier1 mean
        tier_means = (
            merged.groupby("Tier1")["log_growth"]
            .mean()
            .rename("tier_mean_log_growth")
        )
        merged = merged.merge(tier_means, on="Tier1", how="left")
        merged["relative_growth"] = merged["log_growth"] - merged["tier_mean_log_growth"]

        def normalize_col(series):
            floor = series.quantile(0.05)
            cap   = series.quantile(0.95)
            if cap == floor:
                return pd.Series(0.5, index=series.index)
            return ((series.clip(floor, cap) - floor) / (cap - floor)).clip(0, 1)

        merged["absolute_growth_score"] = normalize_col(merged["log_growth"])
        merged["relative_growth_score"] = normalize_col(merged["relative_growth"])

        #print(f"Log growth range:      {merged['log_growth'].min():.3f} to {merged['log_growth'].max():.3f}")
        #print(f"Relative growth range: {merged['relative_growth'].min():.3f} to {merged['relative_growth'].max():.3f}")
        #print("\nTier mean log growth:")
        #print(tier_means.round(3).to_string())

        self.yoy_metrics  = merged[[
            "Legal Name", "RAUM_cur", "RAUM_prev",
            "log_growth", "absolute_growth_score",
            "tier_mean_log_growth", "relative_growth", "relative_growth_score"
        ]]
        self.yoy_computed = True
        return self.yoy_metrics

    # ─────────────────────────────────────────────
    # Scoring methods
    # ─────────────────────────────────────────────
    def raum_score(self, df):
        df['class_bucket'] = df.apply(assign_class_bucket, axis=1)

        def score_row(row):
            r = row['Total RAUM']
            if pd.isna(r) or r <= 0:
                return 0
            bucket = row['class_bucket']
            low, high = class_aum_ranges.get(bucket, (500e6, 1e9))
            if low <= r <= high:
                return 1.0
            elif low * 0.7 <= r <= high * 1.3:
                return 0.6
            else:
                return 0.1

        df["raum_score"] = df.apply(score_row, axis=1)
        return df

    def diversification_score(self, df):
        if not self.tiers_extracted:
            raise RuntimeError("Call extract_classification_tiers before diversification_score.")
        max_count = max(self.portfolio_counts_dict.values()) if any(self.portfolio_counts_dict.values()) else 1

        def score_row(row):
            t1 = row.get('Tier1', '')
            existing = self.portfolio_counts_dict.get(t1, 0)
            return (max_count - existing) / max_count

        df["diversification_score"] = df.apply(score_row, axis=1)
        return df

    def suit_penalty(self, row):
        penalty    = 1.0
        regulatory = str(row.get("Regulatory Suit", "")).strip().lower()
        civil      = str(row.get("Civil Suit",      "")).strip().lower()
        criminal   = str(row.get("Criminal Suit",   "")).strip().lower()

        if criminal == "y":
            return 0.0
        if regulatory == "y":
            penalty *= 0.05
        if civil == "y":
            penalty *= 0.85
        return penalty

    def extract_classification_tiers(self, df):
        df["top_classification"] = (
            df["ClassificationString"]
            .str.split(";").str[0]
            .str.strip()
            .str.replace(r"^\d+:\s*", "", regex=True)
            .str.replace(r"\s*\([0-9\.]+\)\s*$", "", regex=True)
            .str.strip()
        )
        tiers = df["top_classification"].str.split(">", expand=True).apply(
            lambda col: col.str.strip()
        )
        df["Tier1"] = tiers[0]
        df["Tier2"] = tiers[1]
        df["Tier3"] = tiers[2] if tiers.shape[1] > 2 else None
        self.tiers_extracted = True
        return df

    # ─────────────────────────────────────────────
    # Main rank — uses self.current_df
    # ─────────────────────────────────────────────
    def rank(self):
        if self.current_df is None:
            raise RuntimeError("current_df is required. Pass it when initializing RankingAlgorithm.")
        if not self.yoy_computed:
            self.compute_yoy_growth()

        #print(f"\nUsing weights: {self.weights}")

        df = self.current_df.copy()
        filing_col = "FilingMonth" if "FilingMonth" in df.columns else "Filing Month"
        df = df.rename(columns={filing_col: "FilingMonth"})

        numeric_cols = ["Total RAUM"] + [
            "AUM w individuals", "AUM w high nw individuals",
            "AUM w banks/thrift institutions", "AUM w investment companies",
            "AUM w business development companies", "AUM w pooled vehicles",
            "AUM w pension and profit sharing plans", "AUM w charitable organizations",
            "AUM w government entities", "AUM w other investment advisors",
            "AUM w insurance companies", "AUM w sovereign wealth funds",
            "AUM w corps or businesses not listed", "AUM w other"
        ]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(
                    df[col].astype(str).str.replace(',','').str.replace('$','').str.strip(),
                    errors='coerce'
                ).fillna(0)

        # Deduplicate
        df = deduplicate_firms(df)  

        # Form D — only compute if weight is non-zero
        if self.weights['formd'] != 0:
            if self.formd_df is None:
                self.formd_df = compute_formd_metrics()
            self.formd_df["merge_key"] = self.formd_df["Legal Name"].str.upper().str.strip()
            df["merge_key"] = df["Legal Name"].str.upper().str.strip()
            df = df.merge(
                self.formd_df[["merge_key","latest_amount","formd_score"]],
                on="merge_key", how="left"
            )
            df["formd_score"] = df["formd_score"].fillna(0.0)

        # Classification tiers + scores
        df = self.extract_classification_tiers(df)
        df = self.raum_score(df)
        df = self.diversification_score(df)

        # YoY growth merging
        if self.yoy_computed and self.yoy_metrics is not None:
            df = df.merge(
                self.yoy_metrics[[
                    "Legal Name",
                    "log_growth", "absolute_growth_score",
                    "relative_growth", "relative_growth_score"
                ]],
                on="Legal Name", how="left"
            )
            df["absolute_growth_score"] = df["absolute_growth_score"].fillna(0.5)
            df["relative_growth_score"] = df["relative_growth_score"].fillna(0.5)
        else:
            df["log_growth"]             = np.nan
            df["relative_growth"]        = np.nan
            df["absolute_growth_score"]  = 0.0
            df["relative_growth_score"]  = 0.0

        # Total score
        if "formd_score" not in df.columns: #zero for now
             df["formd_score"] = 0.0


        df["Total Score"] = (
            df["raum_score"]            * self.weights["raum"] +
            df["diversification_score"] * self.weights["diversification"] +
            df["formd_score"]           * self.weights["formd"] +
            df["absolute_growth_score"] * self.weights["absolute_growth"] +
            df["relative_growth_score"] * self.weights["relative_growth"]
        )

        df["suit_penalty_val"] = df.apply(self.suit_penalty, axis=1)
        df["Total Score"]      = df["Total Score"] * df["suit_penalty_val"]

        df = df.sort_values("Total Score", ascending=False)
        df["Rank"] = range(1, len(df) + 1)
        return df


# ─────────────────────────────────────────────
# Runner
# ─────────────────────────────────────────────
def check_algo():
    df_raw = pd.read_csv(
        "/Users/zachdeitch/Kudu Project/Ranking/FINALTABLE(Sheet1).csv",
        encoding="cp1252",
        low_memory=False
    )
    df_raw = df_raw.rename(columns={"Filing Month": "FilingMonth"})

    # Load 2024 FINALTABLE if available
    prev_df   = None
    prev_path = "/Users/zachdeitch/Desktop/Master Folder/FINALTABLE_2024.csv"
    if os.path.exists(prev_path):
        print("Loading 2024 FINALTABLE for YoY growth...")
        prev_df = pd.read_csv(prev_path, encoding="latin1", low_memory=False)
        prev_df = prev_df.rename(columns={"Filing Month": "FilingMonth"})
    else:
        print("⚠️  2024 FINALTABLE not found — skipping YoY growth.")

    algo = RankingAlgorithm(
        portfolio_counts_dict=toy_tier1_portfolio,
        current_df=df_raw,
        prev_df=prev_df,
        # weights=DEFAULT_WEIGHTS  # ← swap in custom dict here if needed
    )

    algo.compute_yoy_growth()

    ranked = algo.rank()

    print(ranked[[
        "Rank", "Legal Name", "class_bucket",
        "raum_score", "diversification_score",
        "formd_score", "suit_penalty_val", "Total Score"
    ]].head(15).to_string())

    ranked.to_csv("ranked_output.csv", index=False)
    print("\nSaved ranked_output.csv")

    print("\n=== TOP 10 FIRMS ===\n")
    print(ranked[[
        "Rank", "Legal Name", "class_bucket",
        "Total Score", "raum_score", "diversification_score", "formd_score"
    ]].head(10).to_string())


#check_algo()


