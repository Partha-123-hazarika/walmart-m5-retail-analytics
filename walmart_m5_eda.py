"""
================================================================================
Project: Walmart M5 Retail Demand & Promotional Uplift — Exploratory Data Analysis
Author:  Partha Pratim Hazarika
Dataset: M5 Forecasting Accuracy (30,490 SKUs across 10 stores in CA, TX, WI)
Period:  January 29, 2011 - June 19, 2016 (1,941 evaluation days)

Purpose:
    1. Audit data completeness, schema integrity, and zero-sale sparsity from data/raw/.
    2. Aggregate daily demand safely in memory (avoiding 46.88M-row RAM spikes).
    3. Visualize category trends, weekday seasonality, retail price distributions,
       and calendar event uplift at 300 DPI for GitHub documentation.
    4. Run Welch's two-sample t-tests to validate whether SNAP benefit days
       generate a statistically significant lift in daily unit volume.
================================================================================
"""

import os
import pandas as pd
import numpy as np
import matplotlib

# Use the non-interactive 'Agg' backend so matplotlib saves 300 DPI PNGs cleanly
# in VS Code without opening blocking GUI pop-up windows during execution.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# ------------------------------------------------------------------------------
# CONFIGURATION & DIRECTORY PATHS (Matches your exact VS Code Explorer structure)
# ------------------------------------------------------------------------------
sns.set_theme(style="whitegrid", palette="muted")

RAW_DIR = os.path.join("data", "raw")
OUTPUT_DIR = "images"
os.makedirs(OUTPUT_DIR, exist_ok=True)  # Creates ./images/ in the project root

# ------------------------------------------------------------------------------
# STEP 1: MEMORY-SAFE DATA INGESTION & TYPE DOWNCASTING
# ------------------------------------------------------------------------------
print("Step 1/5: Loading M5 datasets from data/raw/ with memory-efficient types...")

# Load only the calendar columns required for temporal, SNAP, and event analysis
calendar = pd.read_csv(
    os.path.join(RAW_DIR, "calendar.csv"),
    usecols=[
        "d", "date", "wm_yr_wk", "weekday", "wday", "month", "year",
        "event_name_1", "event_type_1", "snap_CA", "snap_TX", "snap_WI"
    ]
)
calendar["date"] = pd.to_datetime(calendar["date"])

# Downcast categorical strings and numeric columns to reduce memory footprint by ~60%
prices = pd.read_csv(
    os.path.join(RAW_DIR, "sell_prices.csv"),
    dtype={
        "store_id": "category",
        "item_id": "category",
        "wm_yr_wk": "int16",
        "sell_price": "float32"
    }
)

# Load your 1,941-day evaluation dataset from data/raw/
sales_path = os.path.join(RAW_DIR, "sales_train_evaluation.csv")
sales = pd.read_csv(sales_path)

# ------------------------------------------------------------------------------
# STEP 2: DATA INTEGRITY & ZERO-INFLATION SPARSITY AUDIT
# ------------------------------------------------------------------------------
day_cols = [col for col in sales.columns if col.startswith("d_")]
sales_matrix = sales[day_cols].values

zero_sparsity_pct = (sales_matrix == 0).mean() * 100
missing_sales_count = np.isnan(sales_matrix).sum()
missing_prices_count = prices["sell_price"].isna().sum()

print("\n" + "=" * 62)
print("1. DATA INTEGRITY & ZERO-INFLATION AUDIT")
print("=" * 62)
print(f"Dataset Path Loaded:    {sales_path}")
print(f"Active Store-SKU Rows:  {sales.shape[0]:,}")
print(f"Total Days Covered:     {len(day_cols):,} ({calendar['date'].min().date()} to {calendar['date'].max().date()})")
print(f"Total Daily Cell Count: {sales_matrix.size:,}")
print(f"Zero-Sale Sparsity:     {zero_sparsity_pct:.2f}%  (intermittent demand & pre-launch zeros)")
print(f"Missing Sales Cells:    {missing_sales_count}")
print(f"Missing Price Records:  {missing_prices_count}")

# ------------------------------------------------------------------------------
# STEP 3: PRE-AGGREGATION & RESHAPING (WIDE-TO-LONG TRANSFORMATION)
# ------------------------------------------------------------------------------
# Grouping to State x Store x Category BEFORE melting reduces 30,490 rows to 30 rows,
# preventing multi-gigabyte RAM spikes while keeping exact state/category totals.
print("\nStep 2/5: Aggregating store-category demand and joining calendar attributes...")

grouped_sales = (
    sales.groupby(["state_id", "store_id", "cat_id"], observed=True)[day_cols]
    .sum()
    .reset_index()
)

daily_long = grouped_sales.melt(
    id_vars=["state_id", "store_id", "cat_id"],
    value_vars=day_cols,
    var_name="d",
    value_name="units_sold"
).merge(calendar, on="d", how="left")

# ------------------------------------------------------------------------------
# STEP 4: VISUALIZATION 1 — MONTHLY DEMAND TRAJECTORY BY CATEGORY (2011–2016)
# ------------------------------------------------------------------------------
print("Step 3/5: Generating Chart 1 (Monthly Category Demand Trajectory)...")

daily_long["year_month"] = daily_long["date"].dt.to_period("M").dt.to_timestamp()
monthly_cat = (
    daily_long.groupby(["year_month", "cat_id"], observed=True)["units_sold"]
    .sum()
    .reset_index()
)

plt.figure(figsize=(12, 4.8))
sns.lineplot(data=monthly_cat, x="year_month", y="units_sold", hue="cat_id", linewidth=2)
plt.title("Monthly Unit Demand Trajectory by Product Category (2011–2016)", fontsize=13, fontweight="bold")
plt.xlabel("Date")
plt.ylabel("Monthly Units Sold")
plt.legend(title="Category")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "eda_01_monthly_category_trend.png"), dpi=300)
plt.close()

# ------------------------------------------------------------------------------
# STEP 5: VISUALIZATION 2 — DAY-OF-WEEK SEASONALITY ACROSS STATES
# ------------------------------------------------------------------------------
print("Step 4/5: Generating Chart 2 (Day-of-Week Seasonality Boxplot)...")

day_order = ["Saturday", "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
store_day = (
    daily_long.groupby(["date", "state_id", "weekday"], observed=True)["units_sold"]
    .sum()
    .reset_index()
)

plt.figure(figsize=(12, 4.8))
sns.boxplot(
    data=store_day,
    x="weekday",
    y="units_sold",
    hue="state_id",
    order=day_order,
    showfliers=False
)
plt.title("Daily Unit Demand Distribution by Day of Week & State", fontsize=13, fontweight="bold")
plt.xlabel("Day of Week")
plt.ylabel("Daily Units Sold (State Total)")
plt.legend(title="State")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "eda_02_weekday_demand_boxplot.png"), dpi=300)
plt.close()

# ------------------------------------------------------------------------------
# STEP 6: HYPOTHESIS TESTING — SNAP BENEFIT PROMOTIONAL LIFT (WELCH'S T-TEST)
# ------------------------------------------------------------------------------
state_daily = (
    daily_long.groupby(["date", "state_id", "snap_CA", "snap_TX", "snap_WI"], observed=True)["units_sold"]
    .sum()
    .reset_index()
)

snap_results = []
for state_code in ["CA", "TX", "WI"]:
    state_subset = state_daily[state_daily["state_id"] == state_code]
    snap_flag_col = f"snap_{state_code}"

    snap_days = state_subset[state_subset[snap_flag_col] == 1]["units_sold"]
    non_snap_days = state_subset[state_subset[snap_flag_col] == 0]["units_sold"]

    lift_pct = ((snap_days.mean() - non_snap_days.mean()) / non_snap_days.mean()) * 100
    t_stat, p_val = stats.ttest_ind(snap_days, non_snap_days, equal_var=False)

    snap_results.append({
        "State": state_code,
        "Non_SNAP_Avg": round(non_snap_days.mean(), 1),
        "SNAP_Avg": round(snap_days.mean(), 1),
        "Unit_Lift_Pct": f"+{lift_pct:.2f}%",
        "Welch_t_Stat": round(t_stat, 2),
        "p_value": f"{p_val:.2e}"
    })

snap_df = pd.DataFrame(snap_results)
print("\n" + "=" * 62)
print("2. SNAP BENEFIT LIFT HYPOTHESIS TEST (WELCH'S TWO-SAMPLE T-TEST)")
print("=" * 62)
print(snap_df.to_string(index=False))

# ------------------------------------------------------------------------------
# STEP 7: VISUALIZATION 3 — RETAIL PRICE DISTRIBUTION & CALENDAR EVENT UPLIFT
# ------------------------------------------------------------------------------
print("\nStep 5/5: Generating Chart 3 (Price Dispersion & Event Demand)...")

prices["cat_id"] = prices["item_id"].str.split("_").str[0]

fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))

sns.violinplot(
    data=prices[prices["sell_price"] <= 25],
    x="cat_id",
    y="sell_price",
    inner="quartile",
    ax=axes[0]
)
axes[0].set_title("Retail Price Distribution by Category (<= $25)", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Category")
axes[0].set_ylabel("Sell Price ($ USD)")

event_daily = daily_long.copy()
event_daily["event_type_1"] = event_daily["event_type_1"].fillna("No Event")

event_summary = (
    event_daily.groupby(["date", "event_type_1"], observed=True)["units_sold"]
    .sum()
    .reset_index()
    .groupby("event_type_1")["units_sold"]
    .mean()
    .sort_values(ascending=False)
    .reset_index()
)

sns.barplot(
    data=event_summary,
    x="units_sold",
    y="event_type_1",
    hue="event_type_1",
    palette="Blues_d",
    legend=False,
    ax=axes[1]
)
axes[1].set_title("Average Enterprise Daily Units by Calendar Event Type", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Average Daily Units Sold")
axes[1].set_ylabel("Event Category")

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "eda_03_price_and_events.png"), dpi=300)
plt.close()

# ------------------------------------------------------------------------------
# EXECUTION SUMMARY
# ------------------------------------------------------------------------------
print("\n" + "=" * 62)
print("EDA COMPLETE! All high-resolution charts saved to ./images/:")
print(" - images/eda_01_monthly_category_trend.png")
print(" - images/eda_02_weekday_demand_boxplot.png")
print(" - images/eda_03_price_and_events.png")
print("=" * 62)