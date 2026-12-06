import numpy as np
import pandas as pd
import pandera.pandas as pa

CANONICAL_DUPLICATE_KEY = [
    "market_name",
    "commodity_name",
    "unit",
    "price_type",
    "date",
]

RAW_DUPLICATE_KEY = [
    "market_name",
    "commodity_name",
    "unit",
    "price_type",
    "reference_period_start",
]

PROCESSED_DUPLICATE_KEY = [
    "market_name",
    "commodity_name",
    "unit",
    "date",
]


class DataValidationError(ValueError):
    """Raised when a dataset fails Pandera schema or data-quality checks."""


def _is_non_empty_text(series: pd.Series) -> pd.Series:
    """Return True for non-null string/categorical values with non-whitespace characters."""
    non_null = series.notna()
    stripped = series.where(non_null, "").astype(str).str.strip()
    return non_null & (stripped.str.len() > 0)


def _is_numeric_series(series: pd.Series) -> bool:
    """Check whether a Series has a non-boolean numeric dtype."""
    return bool(
        pd.api.types.is_numeric_dtype(series)
        and not pd.api.types.is_bool_dtype(series)
    )


def _is_non_negative_numeric(series: pd.Series) -> pd.Series:
    """Return True where values are finite and >= 0."""
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.notna() & np.isfinite(numeric) & (numeric >= 0)


def _is_valid_date(series: pd.Series) -> pd.Series:
    """Return True where values parse to valid non-null dates."""
    non_null = series.notna()
    parsed = pd.to_datetime(series, errors="coerce")
    return non_null & parsed.notna()


def _duplicate_check(subset: list[str], label: str) -> pa.Check:
    """Build a DataFrame-level check ensuring no duplicate rows on identifying keys."""

    def _no_duplicates(df: pd.DataFrame) -> pd.Series:
        if not all(col in df.columns for col in subset):
            return pd.Series(True, index=df.index)
        return ~df.duplicated(subset=subset, keep=False)

    return pa.Check(
        _no_duplicates,
        error=f"Duplicate records detected on {label}: {subset}",
    )


def _text_column(name: str) -> pa.Column:
    """Create a required, non-null, non-empty text column validator."""
    return pa.Column(
        nullable=False,
        coerce=False,
        checks=[
            pa.Check(
                _is_non_empty_text,
                error=f"{name} must be a non-empty string",
            )
        ],
    )


def _price_column(name: str) -> pa.Column:
    """Create a required, non-null, finite non-negative numeric price validator."""
    return pa.Column(
        nullable=False,
        coerce=False,
        checks=[
            pa.Check(
                _is_numeric_series,
                error=f"{name} must have a numeric dtype",
            ),
            pa.Check(
                _is_non_negative_numeric,
                error=f"{name} must be finite and non-negative (>= 0)",
            ),
        ],
    )


def _date_column(name: str) -> pa.Column:
    """Create a required, non-null valid date column validator."""
    return pa.Column(
        nullable=False,
        coerce=False,
        checks=[
            pa.Check(
                _is_valid_date,
                error=f"{name} must contain valid dates",
            )
        ],
    )


# Canonical Pandera schema for food price datasets (Task 532)
FOOD_PRICE_SCHEMA = pa.DataFrameSchema(
    columns={
        "market_name": _text_column("market_name"),
        "commodity_name": _text_column("commodity_name"),
        "commodity_category": _text_column("commodity_category"),
        "price": _price_column("price"),
        "unit": _text_column("unit"),
        "price_type": _text_column("price_type"),
        "date": _date_column("date"),
        "target_next_month_price": _price_column("target_next_month_price"),
    },
    checks=[_duplicate_check(CANONICAL_DUPLICATE_KEY, "identifying columns")],
    strict=False,
    coerce=False,
)


# Raw HDX HAPI CSV schema validated before preprocessing
RAW_FOOD_PRICE_SCHEMA = pa.DataFrameSchema(
    columns={
        "market_name": _text_column("market_name"),
        "commodity_name": _text_column("commodity_name"),
        "commodity_category": _text_column("commodity_category"),
        "price": _price_column("price"),
        "unit": _text_column("unit"),
        "price_type": _text_column("price_type"),
        "reference_period_start": _date_column("reference_period_start"),
    },
    checks=[_duplicate_check(RAW_DUPLICATE_KEY, "raw identifying columns")],
    strict=False,
    coerce=False,
)


# Processed modeling dataset schema validated before training
PROCESSED_FOOD_PRICE_SCHEMA = pa.DataFrameSchema(
    columns={
        "date": _date_column("date"),
        "market_name": _text_column("market_name"),
        "commodity_name": _text_column("commodity_name"),
        "commodity_category": _text_column("commodity_category"),
        "unit": _text_column("unit"),
        "current_price": _price_column("current_price"),
        "lag_1m": _price_column("lag_1m"),
        "lag_2m": _price_column("lag_2m"),
        "lag_3m": _price_column("lag_3m"),
        "rolling_mean_3m": _price_column("rolling_mean_3m"),
        "rolling_std_3m": _price_column("rolling_std_3m"),
        "target_next_month_price": _price_column("target_next_month_price"),
    },
    checks=[_duplicate_check(PROCESSED_DUPLICATE_KEY, "processed identifying columns")],
    strict=False,
    coerce=False,
)


def _format_schema_errors(stage: str, exc: pa.errors.SchemaErrors) -> str:
    """Format Pandera SchemaErrors into a readable report without altering data."""
    lines = [f"Pandera data validation failed during {stage}:"]

    if exc.failure_cases is not None and not exc.failure_cases.empty:
        grouped = exc.failure_cases.groupby(["column", "check"], dropna=False)
        for (column, check), group in grouped:
            col_name = column if pd.notna(column) else "<DataFrame>"
            sample_vals = group["failure_case"].head(5).tolist()
            sample_idx = group["index"].dropna().head(5).tolist()
            lines.append(
                f"  - Column '{col_name}' failed '{check}' "
                f"({len(group)} case(s), sample values={sample_vals}, sample rows={sample_idx})"
            )
    else:
        lines.append(f"  - {exc}")

    return "\n".join(lines)


def _run_validation(df: pd.DataFrame, schema: pa.DataFrameSchema, stage: str) -> pd.DataFrame:
    """Run lazy Pandera validation and raise DataValidationError on any failure."""
    try:
        return schema.validate(df, lazy=True)
    except pa.errors.SchemaErrors as exc:
        raise DataValidationError(_format_schema_errors(stage, exc)) from exc
    except pa.errors.SchemaError as exc:
        raise DataValidationError(f"Pandera data validation failed during {stage}: {exc}") from exc


def validate_food_price_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validate a DataFrame against the canonical 8-column FOOD_PRICE_SCHEMA."""
    return _run_validation(df, FOOD_PRICE_SCHEMA, "canonical food-price validation")


def validate_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validate raw HDX HAPI food price records before preprocessing."""
    return _run_validation(df, RAW_FOOD_PRICE_SCHEMA, "raw dataset validation")


def validate_processed_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validate processed modeling records without modifying the input DataFrame."""
    validated = _run_validation(df, PROCESSED_FOOD_PRICE_SCHEMA, "processed dataset validation")

    # Also verify against the canonical 8-column schema using a non-mutating view
    canonical_view = df.assign(
        price=df["current_price"],
        price_type="Retail",
    )
    _run_validation(
        canonical_view,
        FOOD_PRICE_SCHEMA,
        "processed canonical schema validation",
    )
    return validated
