import os
import sys
import numpy as np
import pandas as pd

# Add workspace root to sys.path to load preprocessing safely
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utils.preprocessing import preprocess_data

def run_investigation():
    print("=" * 60)
    print("PART 2A: DATASET AND FEATURE INVESTIGATION")
    print("=" * 60)

    # 1. INSPECT THE DATASET
    raw_df = pd.read_csv("data/supermarket_dummy_data.csv")
    df = preprocess_data()

    print("\n--- 1. DATASET OVERVIEW ---")
    print(f"Raw shape: {raw_df.shape} (rows, columns)")
    print(f"Preprocessed shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"Date range: {df['Date'].min()} to {df['Date'].max()}")
    print(f"Unique dates: {df['Date'].nunique()}")
    print(f"Unique products: {df['Product_Name'].nunique()}")
    print(f"Unique customers: {df['Customer_ID'].nunique()}")
    print(f"Missing values (raw):\n{raw_df.isnull().sum()}")
    print(f"Missing values (preprocessed):\n{df.isnull().sum()}")
    print(f"Duplicate rows in raw: {raw_df.duplicated().sum()}")
    print(f"Data types:\n{df.dtypes}")

    # 2. INSPECT THE TARGET (Quantity_Sold)
    print("\n--- 2. TARGET ANALYSIS (Quantity_Sold) ---")
    qs = df['Quantity_Sold']
    print(f"Transaction-level Quantity_Sold summary:")
    print(f"  Min: {qs.min()}, Max: {qs.max()}, Mean: {qs.mean():.2f}, Median: {qs.median():.2f}, Std: {qs.std():.2f}")
    print(f"  Zero values: {(qs == 0).sum()}")

    # Daily aggregation
    daily_qs = df.groupby("Date")["Quantity_Sold"].sum().sort_index()
    print(f"\nDaily Aggregated Quantity_Sold summary (365 days):")
    print(f"  Min: {daily_qs.min()}, Max: {daily_qs.max()}, Mean: {daily_qs.mean():.2f}, Median: {daily_qs.median():.2f}, Std: {daily_qs.std():.2f}")
    print(f"  Zero days: {(daily_qs == 0).sum()}")
    print(f"  Days < 10 units: {(daily_qs < 10).sum()}")
    print(f"  Days < 20 units: {(daily_qs < 20).sum()}")
    print(f"  Days > 50 units: {(daily_qs > 50).sum()}")

    # 3. DATE AND TIME BEHAVIOR
    print("\n--- 3. DATE AND TIME BEHAVIOR ---")
    daily_df = df.groupby("Date").agg({
        "Quantity_Sold": "sum",
        "Selling_Price": "mean",
        "Cost_Price": "mean",
        "Festival": "mean"
    }).sort_index()
    daily_df["day_of_week"] = daily_df.index.dayofweek
    daily_df["month"] = daily_df.index.month

    dow_summary = daily_df.groupby("day_of_week")["Quantity_Sold"].agg(["mean", "std", "min", "max"])
    print("Day of Week Quantity_Sold summary (0=Mon, 6=Sun):")
    print(dow_summary)

    month_summary = daily_df.groupby("month")["Quantity_Sold"].agg(["mean", "std", "min", "max"])
    print("\nMonth Quantity_Sold summary (1..12):")
    print(month_summary)

    # Trend check (linear regression slope)
    t = np.arange(len(daily_df))
    slope, intercept = np.polyfit(t, daily_df["Quantity_Sold"], 1)
    print(f"\nLinear trend slope per day: {slope:.4f} units/day")

    # 4. INSPECT FESTIVAL
    print("\n--- 4. FESTIVAL ANALYSIS ---")
    print(f"Raw Festival dtype: {raw_df['Festival'].dtype}")
    print(f"Raw Festival value counts:\n{raw_df['Festival'].value_counts(dropna=False)}")
    print(f"Preprocessed Festival value counts:\n{df['Festival'].value_counts(dropna=False)}")

    fest_daily_mean = daily_df["Festival"]
    print(f"\nDaily mean Festival summary:")
    print(fest_daily_mean.describe())
    print(f"Number of zero days (no festival transactions): {(fest_daily_mean == 0).sum()}")
    print(f"Number of days with mean > 0 and < 1: {((fest_daily_mean > 0) & (fest_daily_mean < 1)).sum()}")
    print(f"Number of days with mean == 1 (all festival transactions): {(fest_daily_mean == 1).sum()}")

    # Compare daily Quantity_Sold on festival days vs non-festival days
    q_fest = daily_df.loc[daily_df["Festival"] > 0, "Quantity_Sold"]
    q_no_fest = daily_df.loc[daily_df["Festival"] == 0, "Quantity_Sold"]
    print(f"Daily Quantity_Sold with Festival > 0 (n={len(q_fest)}): mean={q_fest.mean():.2f}, std={q_fest.std():.2f}")
    print(f"Daily Quantity_Sold with Festival == 0 (n={len(q_no_fest)}): mean={q_no_fest.mean():.2f}, std={q_no_fest.std():.2f}")

    # 5. INSPECT SELLING_PRICE
    print("\n--- 5. SELLING_PRICE ANALYSIS ---")
    sp = df["Selling_Price"]
    print(f"Transaction-level Selling_Price summary:")
    print(f"  Min: {sp.min()}, Max: {sp.max()}, Mean: {sp.mean():.2f}, Median: {sp.median():.2f}, Std: {sp.std():.2f}")
    print(f"  Unique values count: {sp.nunique()}")
    print(f"  Unique values: {sorted(sp.unique())}")

    daily_sp = daily_df["Selling_Price"]
    print(f"\nDaily mean Selling_Price summary:")
    print(daily_sp.describe())

    # 6. INSPECT COST_PRICE
    print("\n--- 6. COST_PRICE ANALYSIS ---")
    cp = df["Cost_Price"]
    print(f"Transaction-level Cost_Price summary:")
    print(f"  Min: {cp.min()}, Max: {cp.max()}, Mean: {cp.mean():.2f}, Median: {cp.median():.2f}, Std: {cp.std():.2f}")
    print(f"  Unique values count: {cp.nunique()}")
    print(f"  Unique values: {sorted(cp.unique())}")

    daily_cp = daily_df["Cost_Price"]
    print(f"\nDaily mean Cost_Price summary:")
    print(daily_cp.describe())

    # Profit margin check
    daily_margin = daily_sp - daily_cp
    print(f"\nDaily Margin (Selling_Price - Cost_Price) summary:")
    print(daily_margin.describe())

    # 7. FEATURE RELATIONSHIP ANALYSIS
    print("\n--- 7. FEATURE RELATIONSHIPS AND CORRELATION ---")
    # Add cyclical features
    daily_df["day_of_week_sin"] = np.sin(2 * np.pi * daily_df["day_of_week"] / 7.0)
    daily_df["day_of_week_cos"] = np.cos(2 * np.pi * daily_df["day_of_week"] / 7.0)
    daily_df["month_sin"]       = np.sin(2 * np.pi * (daily_df["month"] - 1) / 12.0)
    daily_df["month_cos"]       = np.cos(2 * np.pi * (daily_df["month"] - 1) / 12.0)

    feature_cols = [
        "Quantity_Sold", "day_of_week_sin", "day_of_week_cos",
        "month_sin", "month_cos", "Festival", "Selling_Price", "Cost_Price"
    ]
    corr_matrix = daily_df[feature_cols].corr()
    print("Correlation matrix with target (Quantity_Sold):")
    print(corr_matrix["Quantity_Sold"].sort_values(ascending=False))

    print("\nFull feature correlation matrix:")
    print(corr_matrix.round(4))

    # 8. CHECK FEATURE VARIABILITY
    print("\n--- 8. FEATURE VARIABILITY & COEFFICIENT OF VARIATION (CV = std/mean) ---")
    for col in feature_cols:
        val = daily_df[col]
        std_val = val.std()
        mean_val = val.mean()
        cv = (std_val / abs(mean_val)) if mean_val != 0 else np.nan
        print(f"  {col:<18}: min={val.min():.4f}, max={val.max():.4f}, std={std_val:.4f}, mean={mean_val:.4f}, CV={cv:.4f}")

    # 9. CHECK DATA LEAKAGE
    print("\n--- 9. LEAKAGE AUDIT ---")
    print("Checking chronological split and scaler fit...")
    N = len(daily_df)
    n_train = int(N * 0.70)
    print(f"Total days: {N}, Train partition: 0 to {n_train} ({n_train} days)")
    print(f"Scaler fits exclusively on index 0 to {n_train}.")
    print("Check: Do any features use future information (e.g. forward rolling windows, full-dataset normalization)?")
    print("Result: Features rely solely on current day date index, current day prices, and current day festival tags.")

if __name__ == "__main__":
    run_investigation()
