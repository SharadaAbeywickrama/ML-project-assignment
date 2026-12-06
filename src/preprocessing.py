import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_validation import validate_processed_data, validate_raw_data  # noqa: E402

RAW_PATH = ROOT / "data" / "raw" / "hdx_hapi_food_price_lka.csv"
PROCESSED_PATH = ROOT / "data" / "processed" / "food_price_processed.csv"

# Dense continuous retail monitoring begins in June 2023
DENSE_START_DATE = "2023-06-01"
PRICE_TYPE_FILTER = "Retail"

MARKET_NAME_FIXES = {
    "Keppetipola (DEC}": "Keppetipola (DEC)",
    "Mulaitivu": "Mullativu",
}

REQUIRED_RAW_COLUMNS = [
    "admin1_name",
    "admin2_name",
    "market_name",
    "lat",
    "lon",
    "commodity_category",
    "commodity_name",
    "unit",
    "price_type",
    "currency_code",
    "price",
    "reference_period_start",
]

OUTPUT_COLUMNS = [
    "date",
    "year",
    "month",
    "quarter",
    "month_sin",
    "month_cos",
    "admin1_name",
    "admin2_name",
    "market_name",
    "lat",
    "lon",
    "commodity_category",
    "commodity_name",
    "unit",
    "current_price",
    "lag_1m",
    "lag_2m",
    "lag_3m",
    "rolling_mean_3m",
    "rolling_std_3m",
    "price_diff_1m",
    "pct_change_1m",
    "target_next_month_price",
]


def preprocess_data() -> pd.DataFrame:
    """Clean Sri Lankan retail food price data and engineer causal lag features."""
    print("Loading Sri Lanka food price dataset...")
    df = pd.read_csv(RAW_PATH, low_memory=False)
    validate_raw_data(df)
    print("Raw dataset passed Pandera validation.")

    missing_columns = [col for col in REQUIRED_RAW_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    initial_rows = len(df)

    # Parse dates and numeric prices
    df["date"] = pd.to_datetime(df["reference_period_start"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df = df.dropna(subset=["date", "price"]).copy()
    df = df[df["price"] > 0].copy()

    # Standardize text fields and known market name typos
    text_cols = [
        "admin1_name",
        "admin2_name",
        "market_name",
        "commodity_category",
        "commodity_name",
        "unit",
        "price_type",
    ]
    for col in text_cols:
        df[col] = df[col].astype(str).str.strip()
    df["market_name"] = df["market_name"].replace(MARKET_NAME_FIXES)

    # Focus on Retail observations in the dense continuous monthly period
    df = df[
        (df["price_type"] == PRICE_TYPE_FILTER) & (df["date"] >= DENSE_START_DATE)
    ].copy()
    print(
        f"Filtered {initial_rows} raw rows -> {len(df)} {PRICE_TYPE_FILTER} rows "
        f"(>= {DENSE_START_DATE})"
    )

    # Deduplicate on series + month if needed, preserving sorted order
    df["ym"] = df["date"].dt.year * 12 + df["date"].dt.month
    df = (
        df.sort_values(["market_name", "commodity_name", "unit", "ym"])
        .drop_duplicates(subset=["market_name", "commodity_name", "unit", "ym"])
        .copy()
    )

    # Build exact calendar-month lookup to avoid shifting across missing months
    series_key = ["market_name", "commodity_name", "unit"]
    price_lookup = df.set_index(series_key + ["ym"])["price"]

    for k in (1, 2, 3):
        lag_idx = pd.MultiIndex.from_arrays(
            [df["market_name"], df["commodity_name"], df["unit"], df["ym"] - k]
        )
        df[f"lag_{k}m"] = lag_idx.map(price_lookup).to_numpy()

    next_idx = pd.MultiIndex.from_arrays(
        [df["market_name"], df["commodity_name"], df["unit"], df["ym"] + 1]
    )
    df["target_next_month_price"] = next_idx.map(price_lookup).to_numpy()

    # Rename current observation price clearly to distinguish from target
    df["current_price"] = df["price"]

    # Causal rolling statistics over [t-2, t-1, t] (strictly no future leakage)
    window_prices = df[["current_price", "lag_1m", "lag_2m"]]
    df["rolling_mean_3m"] = window_prices.mean(axis=1)
    df["rolling_std_3m"] = window_prices.std(axis=1, ddof=0)

    # Short-term momentum features
    df["price_diff_1m"] = df["current_price"] - df["lag_1m"]
    df["pct_change_1m"] = df["price_diff_1m"] / df["lag_1m"]

    # Calendar and cyclical seasonal features
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12.0)

    # Keep rows with complete 3-month history and valid next-month target
    before_dropna = len(df)
    df = df.dropna(
        subset=["lag_1m", "lag_2m", "lag_3m", "target_next_month_price"]
    ).copy()
    print(
        f"Dropped {before_dropna - len(df)} boundary/gap rows -> "
        f"{len(df)} modeling rows ready."
    )

    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    df = df[OUTPUT_COLUMNS].sort_values(["date", "market_name", "commodity_name"]).reset_index(drop=True)
    validate_processed_data(df)
    print("Processed dataset passed Pandera validation.")

    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_PATH, index=False)

    print("\nPreprocessing completed!")
    print("Processed shape:", df.shape)
    print(f"Date span: {df['date'].min()} to {df['date'].max()}")
    print(
        f"Districts: {df['admin2_name'].nunique()} | "
        f"Markets: {df['market_name'].nunique()} | "
        f"Commodities: {df['commodity_name'].nunique()}"
    )
    print(f"Saved to: {PROCESSED_PATH}")
    return df


if __name__ == "__main__":
    preprocess_data()
