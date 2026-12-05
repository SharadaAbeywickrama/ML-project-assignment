from pathlib import Path
import pandas as pd

# Project root directory
ROOT = Path(__file__).resolve().parent.parent

# Dataset and report paths
DATA_PATH = ROOT / "data" / "raw" / "hdx_hapi_food_price_lka.csv"
REPORT_PATH = ROOT / "reports" / "data_quality_report.txt"

DENSE_START_DATE = "2023-06-01"


def inspect_dataset() -> None:
    """Inspect the Sri Lankan food price dataset and write a quality report."""
    print("Loading Sri Lanka food price dataset...")
    df = pd.read_csv(DATA_PATH, low_memory=False)
    df["start_date"] = pd.to_datetime(df["reference_period_start"], errors="coerce")

    report = []

    # 1. Dataset overview
    report.append("SRI LANKA FOOD PRICE DATASET INSPECTION (HDX HAPI)")
    report.append("=" * 60)
    report.append(f"Source file: {DATA_PATH.name}")
    report.append(f"Number of rows: {df.shape[0]}")
    report.append(f"Number of columns: {df.shape[1] - 1}")  # exclude helper start_date
    report.append(
        f"Date range: {df['start_date'].min().date()} to {df['start_date'].max().date()}"
    )
    report.append(f"Distinct months: {df['start_date'].dt.to_period('M').nunique()}")
    report.append(f"Distinct quarters: {df['start_date'].dt.to_period('Q').nunique()}")
    report.append(f"Provinces (admin1): {df['admin1_name'].nunique()}")
    report.append(f"Districts (admin2): {df['admin2_name'].nunique()}")
    report.append(f"Markets: {df['market_name'].nunique()}")
    report.append(f"Commodities: {df['commodity_name'].nunique()}")

    # 2. Column information
    raw_cols = [c for c in df.columns if c != "start_date"]
    report.append("\nCOLUMN INFORMATION")
    report.append("=" * 60)
    for col in raw_cols:
        report.append(f"{col}: {df[col].dtype}")

    # 3. Missing values and invalid prices
    report.append("\nMISSING VALUES & DATA VALIDITY")
    report.append("=" * 60)
    missing = df[raw_cols].isnull().sum()
    if (missing > 0).any():
        report.append(missing[missing > 0].to_string())
    else:
        report.append("No missing (null) values in any column.")

    non_positive_prices = int((pd.to_numeric(df["price"], errors="coerce") <= 0).sum())
    report.append(f"Non-positive prices (<= 0): {non_positive_prices}")
    report.append(
        f"Price range (LKR): {df['price'].min():.2f} to {df['price'].max():.2f} "
        f"(median: {df['price'].median():.2f})"
    )

    # 4. Duplicate records
    report.append("\nDUPLICATE RECORDS")
    report.append("=" * 60)
    exact_dups = int(df[raw_cols].duplicated().sum())
    key_dups = int(
        df.duplicated(
            subset=[
                "market_name",
                "commodity_name",
                "price_type",
                "unit",
                "reference_period_start",
            ]
        ).sum()
    )
    report.append(f"Exact duplicate rows: {exact_dups}")
    report.append(f"Duplicate (market, commodity, price_type, unit, date) keys: {key_dups}")

    # 5. Price types, units, and categories
    report.append("\nPRICE TYPES & UNITS")
    report.append("=" * 60)
    report.append("Price types:\n" + df["price_type"].value_counts().to_string())
    report.append("\nUnits:\n" + df["unit"].value_counts().to_string())
    report.append("\nCurrencies:\n" + df["currency_code"].value_counts().to_string())

    report.append("\nCOMMODITY CATEGORY DISTRIBUTION")
    report.append("=" * 60)
    cat_counts = df["commodity_category"].value_counts()
    for cat, count in cat_counts.items():
        pct = (count / len(df)) * 100
        report.append(f"{cat}: {count} records ({pct:.2f}%)")

    # 6. Yearly coverage & dense modeling window
    report.append("\nYEARLY OBSERVATION COUNTS")
    report.append("=" * 60)
    yearly = df["start_date"].dt.year.value_counts().sort_index()
    for yr, count in yearly.items():
        pct = (count / len(df)) * 100
        report.append(f"{yr}: {count} records ({pct:.2f}%)")

    dense_df = df[(df["price_type"] == "Retail") & (df["start_date"] >= DENSE_START_DATE)]
    report.append(
        f"\nDense Retail window (>= {DENSE_START_DATE}): {len(dense_df)} records "
        f"({len(dense_df) / len(df) * 100:.2f}%), "
        f"{dense_df['start_date'].dt.to_period('M').nunique()} consecutive months, "
        f"{dense_df['admin2_name'].nunique()} districts, "
        f"{dense_df['market_name'].nunique()} markets, "
        f"{dense_df['commodity_name'].nunique()} commodities."
    )

    # 7. Known dataset quirks
    report.append("\nKNOWN DATA QUIRKS")
    report.append("=" * 60)
    report.append("- Historical data before 2023-06 is sparse (especially 2018-2022).")
    report.append("- Wholesale records (635 rows) appear only in 2020-2021.")
    report.append("- Minor naming quirks: 'Keppetipola (DEC}' and 'Mulaitivu' (2017) vs 'Mullativu' (2023+).")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(report) + "\n", encoding="utf-8")

    print("Dataset inspection completed!")
    print(f"Report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    inspect_dataset()
