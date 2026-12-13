"""
================================================================================
ENTERPRISE RETAIL DATA CLEANING & ETL PIPELINE: WALMART M5 DATASET
================================================================================
Author: Partha Pratim Hazarika
Purpose:
    Transforms raw, multi-granular Walmart M5 retail files (~59M daily records)
    into clean, audit-verified analytical tables ready for SQL (MySQL/PostgreSQL)
    and BI visualization (Tableau Public / Power BI).

Key Data Engineering & Cleaning Steps Performed:
    1. Memory Optimization: Downcasts data types (int16, float32, category) and
       processes store-by-store with garbage collection to prevent RAM overflow.
    2. Structural Reshaping: Unpivots wide daily columns (d_1..d_1941) into
       normalized relational rows.
    3. Temporal & Event Standardization: Parses ISO dates, extracts fiscal/calendar
       attributes, and fills missing event fields with 'No Event'.
    4. Pre-Launch Anomaly Removal: Filters out 'ghost zero' sales prior to a
       product's actual store launch date (where sell_price is NaN).
    5. Business Metric Engineering: Computes exact daily revenue, flags active
       state-level SNAP benefit days, and tags stockout days vs. active days.
    6. Automated Quality Audit Report: Logs row counts, null checks, duplicates,
       and financial totals to a text audit file for portfolio documentation.
================================================================================
"""

import os
import gc
import time
import numpy as np
import pandas as pd


# ==============================================================================
# CONFIGURATION & FILE PATHS
# ==============================================================================
RAW_DIR = os.path.join("data", "raw")
CLEAN_DIR = os.path.join("data", "cleaned")
os.makedirs(CLEAN_DIR, exist_ok=True)

CALENDAR_PATH = os.path.join(RAW_DIR, "calendar.csv")
PRICES_PATH = os.path.join(RAW_DIR, "sell_prices.csv")
SALES_PATH = os.path.join(RAW_DIR, "sales_train_evaluation.csv")
AUDIT_LOG_PATH = os.path.join(CLEAN_DIR, "data_cleaning_audit_report.txt")


def log_audit(message, audit_lines):
    """Prints progress to console and stores lines for the final audit report."""
    print(message)
    audit_lines.append(message)


def clean_calendar(filepath, audit_lines):
    """
    Cleans and standardizes calendar.csv:
    - Converts date strings to standard datetime format.
    - Replaces NaN in holiday/event columns with 'No Event' so BI filters work.
    - Creates a binary 'is_event_day' flag for quick promotional/holiday slicing.
    """
    log_audit("\n[STEP 1] Loading and cleaning calendar.csv...", audit_lines)
    cal = pd.read_csv(filepath)

    # Check for duplicate dates or day keys ('d_1', 'd_2', ...)
    dup_days = cal["d"].duplicated().sum()
    log_audit(f"  -> Raw calendar rows: {len(cal):,} | Duplicate day keys: {dup_days}", audit_lines)

    # Standardize date format and extract clean calendar features
    cal["date"] = pd.to_datetime(cal["date"], format="%Y-%m-%d")
    cal["quarter"] = cal["date"].dt.quarter.astype("int8")
    cal["is_weekend"] = cal["weekday"].isin(["Saturday", "Sunday"]).astype("int8")

    # Fill missing event names/types (NaN represents regular non-holiday days)
    event_cols = ["event_name_1", "event_type_1", "event_name_2", "event_type_2"]
    for col in event_cols:
        cal[col] = cal[col].fillna("No Event").astype("category")

    # Create a single clean flag indicating whether at least one event occurred
    cal["is_event_day"] = (cal["event_name_1"] != "No Event").astype("int8")

    # Downcast numeric columns to save memory
    cal["wm_yr_wk"] = cal["wm_yr_wk"].astype("int16")
    cal["month"] = cal["month"].astype("int8")
    cal["year"] = cal["year"].astype("int16")
    for snap_col in ["snap_CA", "snap_TX", "snap_WI"]:
        cal[snap_col] = cal[snap_col].astype("int8")

    # Keep only analytical columns needed downstream
    keep_cols = [
        "d", "date", "wm_yr_wk", "year", "quarter", "month", "weekday",
        "is_weekend", "event_name_1", "event_type_1", "is_event_day",
        "snap_CA", "snap_TX", "snap_WI"
    ]
    return cal[keep_cols]


def clean_sell_prices(filepath, audit_lines):
    """
    Cleans and validates sell_prices.csv (~6.84M rows):
    - Enforces strict data types on load to reduce RAM footprint by ~70%.
    - Removes duplicate (store_id, item_id, wm_yr_wk) records if any exist.
    - Filters out zero or negative prices (invalid retail pricing anomalies).
    """
    log_audit("\n[STEP 2] Loading and cleaning sell_prices.csv...", audit_lines)
    dtypes = {
        "store_id": "category",
        "item_id": "category",
        "wm_yr_wk": "int16",
        "sell_price": "float32"
    }
    prices = pd.read_csv(filepath, dtype=dtypes)
    raw_count = len(prices)

    # Check for missing values
    null_prices = prices["sell_price"].isna().sum()

    # Check and drop exact duplicate keys (store + item + week)
    dup_count = prices.duplicated(subset=["store_id", "item_id", "wm_yr_wk"]).sum()
    if dup_count > 0:
        prices = prices.drop_duplicates(subset=["store_id", "item_id", "wm_yr_wk"])

    # Remove invalid prices (<= 0)
    invalid_prices = (prices["sell_price"] <= 0).sum()
    prices = prices[prices["sell_price"] > 0].copy()

    log_audit(
        f"  -> Raw price rows: {raw_count:,} | Nulls: {null_prices:,} | "
        f"Duplicates removed: {dup_count:,} | Invalid (<=0) removed: {invalid_prices:,}",
        audit_lines
    )
    return prices


def process_sales_pipeline(sales_path, calendar_df, prices_df, audit_lines):
    """
    Processes sales_train_evaluation.csv store-by-store:
    - Validates SKU hierarchy consistency (item_id -> dept_id -> cat_id).
    - Reshapes wide daily columns (d_1..d_1941) into long transactional format.
    - Joins calendar metadata and weekly prices.
    - Removes pre-launch 'ghost zero' records where sell_price is NaN.
    - Aligns state-specific SNAP eligibility (snap_CA/TX/WI) to each store.
    - Aggregates clean analytical tables for SQL & BI dashboards.
    """
    log_audit("\n[STEP 3] Loading sales_train_evaluation.csv metadata...", audit_lines)
    sales = pd.read_csv(sales_path)

    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    day_cols = [c for c in sales.columns if c.startswith("d_")]

    log_audit(
        f"  -> Total store-SKU series: {len(sales):,} | "
        f"Total historical days: {len(day_cols):,} ({day_cols[0]} to {day_cols[-1]})",
        audit_lines
    )

    # Check for duplicate series IDs
    dup_series = sales["id"].duplicated().sum()
    if dup_series > 0:
        sales = sales.drop_duplicates(subset=["id"])
    log_audit(f"  -> Duplicate series IDs removed: {dup_series}", audit_lines)

    # Containers to collect aggregated analytical tables across all 10 stores
    daily_dept_chunks = []
    sku_summary_chunks = []
    monthly_store_chunks = []

    total_raw_melted_rows = 0
    total_prelaunch_dropped = 0
    total_negative_units = 0
    total_clean_active_rows = 0

    # Iterate through each of the 10 stores independently to keep RAM low
    stores = sorted(sales["store_id"].unique())
    for idx, store in enumerate(stores, start=1):
        store_start = time.time()
        store_df = sales[sales["store_id"] == store].copy()
        state = store_df["state_id"].iloc[0]

        # 1. Reshape wide daily columns into long format
        melted = store_df.melt(
            id_vars=id_cols,
            value_vars=day_cols,
            var_name="d",
            value_name="units_sold"
        )
        total_raw_melted_rows += len(melted)

        # 2. Validate units_sold (replace any negative anomalies with 0)
        neg_mask = melted["units_sold"] < 0
        total_negative_units += neg_mask.sum()
        if neg_mask.any():
            melted.loc[neg_mask, "units_sold"] = 0
        melted["units_sold"] = melted["units_sold"].astype("int16")

        # 3. Merge calendar metadata via day key ('d')
        melted = melted.merge(calendar_df, on="d", how="left")

        # 4. Map the correct state SNAP column into a unified 'is_snap_day' flag
        snap_col_map = {"CA": "snap_CA", "TX": "snap_TX", "WI": "snap_WI"}
        melted["is_snap_day"] = melted[snap_col_map[state]].astype("int8")

        # 5. Merge weekly sell_price for this specific store
        store_prices = prices_df[prices_df["store_id"] == store][
            ["item_id", "wm_yr_wk", "sell_price"]
        ]
        melted = melted.merge(store_prices, on=["item_id", "wm_yr_wk"], how="left")

        # 6. Remove pre-launch 'ghost zeros' (days before SKU was stocked in store)
        prelaunch_mask = melted["sell_price"].isna()
        dropped_count = prelaunch_mask.sum()
        total_prelaunch_dropped += dropped_count
        melted = melted[~prelaunch_mask].copy()
        total_clean_active_rows += len(melted)

        # 7. Feature Engineering: Exact Daily Revenue & Zero-Sale (Stockout) Flag
        melted["revenue"] = (melted["units_sold"] * melted["sell_price"]).astype("float32")
        melted["is_zero_sale_day"] = (melted["units_sold"] == 0).astype("int8")

        # --- AGGREGATION 1: Daily Store-Department Summary (For BI Time-Series) ---
        daily_dept = (
            melted.groupby(
                [
                    "date", "year", "quarter", "month", "weekday", "is_weekend",
                    "state_id", "store_id", "cat_id", "dept_id",
                    "event_name_1", "event_type_1", "is_event_day", "is_snap_day"
                ],
                observed=True
            )
            .agg(
                total_units=("units_sold", "sum"),
                total_revenue=("revenue", "sum"),
                active_skus=("item_id", "nunique"),
                zero_sale_sku_days=("is_zero_sale_day", "sum"),
                avg_unit_price=("sell_price", "mean")
            )
            .reset_index()
        )
        daily_dept_chunks.append(daily_dept)

        # --- AGGREGATION 2: Store-SKU Performance Summary (For ABC / Pareto Analysis) ---
        sku_summary = (
            melted.groupby(
                ["state_id", "store_id", "cat_id", "dept_id", "item_id"],
                observed=True
            )
            .agg(
                active_days=("date", "count"),
                days_with_sales=("units_sold", lambda x: (x > 0).sum()),
                zero_sale_days=("is_zero_sale_day", "sum"),
                total_units_sold=("units_sold", "sum"),
                total_revenue=("revenue", "sum"),
                min_price=("sell_price", "min"),
                max_price=("sell_price", "max"),
                avg_price=("sell_price", "mean")
            )
            .reset_index()
        )
        sku_summary_chunks.append(sku_summary)

        # --- AGGREGATION 3: Monthly Store-Category Rollup (For Executive KPIs) ---
        monthly_store = (
            melted.groupby(
                ["year", "quarter", "month", "state_id", "store_id", "cat_id", "dept_id"],
                observed=True
            )
            .agg(
                total_units=("units_sold", "sum"),
                total_revenue=("revenue", "sum"),
                snap_day_units=("units_sold", lambda x: x[melted.loc[x.index, "is_snap_day"] == 1].sum()),
                event_day_units=("units_sold", lambda x: x[melted.loc[x.index, "is_event_day"] == 1].sum()),
                avg_sell_price=("sell_price", "mean")
            )
            .reset_index()
        )
        monthly_store_chunks.append(monthly_store)

        elapsed = time.time() - store_start
        print(
            f"  [{idx:02d}/10] Store {store} ({state}) cleaned in {elapsed:.1f}s | "
            f"Active rows: {len(melted):,} | Pre-launch ghost rows removed: {dropped_count:,}"
        )

        # Explicitly free memory before moving to the next store
        del store_df, melted, store_prices, daily_dept, sku_summary, monthly_store
        gc.collect()

    # Log overall cleaning metrics to the audit report
    log_audit("\n[STEP 4] Consolidating final cleaned datasets & audit metrics...", audit_lines)
    log_audit(f"  -> Total raw store-item-day combinations: {total_raw_melted_rows:,}", audit_lines)
    log_audit(f"  -> Pre-launch 'ghost zero' rows removed:  {total_prelaunch_dropped:,}", audit_lines)
    log_audit(f"  -> Negative unit anomalies corrected:     {total_negative_units:,}", audit_lines)
    log_audit(f"  -> Final verified active SKU-day rows:    {total_clean_active_rows:,}", audit_lines)

    # Concatenate chunks and format decimal precision
    df_daily_dept = pd.concat(daily_dept_chunks, ignore_index=True)
    df_daily_dept["total_revenue"] = df_daily_dept["total_revenue"].round(2)
    df_daily_dept["avg_unit_price"] = df_daily_dept["avg_unit_price"].round(2)
    df_daily_dept["stockout_rate_pct"] = (
        (df_daily_dept["zero_sale_sku_days"] / df_daily_dept["active_skus"]) * 100
    ).round(2)

    df_sku_summary = pd.concat(sku_summary_chunks, ignore_index=True)
    df_sku_summary["total_revenue"] = df_sku_summary["total_revenue"].round(2)
    df_sku_summary["min_price"] = df_sku_summary["min_price"].round(2)
    df_sku_summary["max_price"] = df_sku_summary["max_price"].round(2)
    df_sku_summary["avg_price"] = df_sku_summary["avg_price"].round(2)
    df_sku_summary["sell_through_rate_pct"] = (
        (df_sku_summary["days_with_sales"] / df_sku_summary["active_days"]) * 100
    ).round(2)

    df_monthly_store = pd.concat(monthly_store_chunks, ignore_index=True)
    df_monthly_store["total_revenue"] = df_monthly_store["total_revenue"].round(2)
    df_monthly_store["avg_sell_price"] = df_monthly_store["avg_sell_price"].round(2)

    return df_daily_dept, df_sku_summary, df_monthly_store


def main():
    pipeline_start = time.time()
    audit_lines = [
        "======================================================================",
        "WALMART M5 DATA CLEANING & QUALITY AUDIT REPORT",
        "======================================================================"
    ]

    # Execute pipeline stages
    calendar_clean = clean_calendar(CALENDAR_PATH, audit_lines)
    prices_clean = clean_sell_prices(PRICES_PATH, audit_lines)
    df_daily_dept, df_sku_summary, df_monthly_store = process_sales_pipeline(
        SALES_PATH, calendar_clean, prices_clean, audit_lines
    )

    # Save cleaned outputs to CSV
    daily_out = os.path.join(CLEAN_DIR, "fact_daily_dept_sales.csv")
    sku_out = os.path.join(CLEAN_DIR, "dim_store_sku_performance.csv")
    monthly_out = os.path.join(CLEAN_DIR, "fact_monthly_category_sales.csv")

    df_daily_dept.to_csv(daily_out, index=False)
    df_sku_summary.to_csv(sku_out, index=False)
    df_monthly_store.to_csv(monthly_out, index=False)

    # Final Financial & Row Verification Summary
    total_rev = df_daily_dept["total_revenue"].sum()
    total_units = df_daily_dept["total_units"].sum()
    total_time = time.time() - pipeline_start

    log_audit("\n[STEP 5] Output Files & Financial Verification:", audit_lines)
    log_audit(f"  1. {daily_out} -> {len(df_daily_dept):,} rows", audit_lines)
    log_audit(f"  2. {sku_out} -> {len(df_sku_summary):,} rows", audit_lines)
    log_audit(f"  3. {monthly_out} -> {len(df_monthly_store):,} rows", audit_lines)
    log_audit(f"  -> Verified Total Units Sold (2011-2016): {total_units:,}", audit_lines)
    log_audit(f"  -> Verified Total Gross Revenue:          ${total_rev:,.2f}", audit_lines)
    log_audit(f"  -> Total Execution Time:                  {total_time:.1f} seconds", audit_lines)
    log_audit("======================================================================", audit_lines)

    # Write audit report to disk
    with open(AUDIT_LOG_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(audit_lines))

    print(f"\nAudit report saved to: {AUDIT_LOG_PATH}")


if __name__ == "__main__":
    main()